import h5py
import numpy as np
import torch

from datetime import datetime, timedelta
from torch.utils.data import Dataset


# Number of weather categories in BJ_Meteorology.h5 (one-hot, see TaxiBJ ReadMe)
N_WEATHER_TYPES = 17

# Size of the external feature vector produced by TaxiBJDataset:
# temperature, wind speed, weather one-hot (17), holiday flag,
# day-of-week one-hot (7), time-of-day sin/cos (2)
EXTERNAL_DIM = 2 + N_WEATHER_TYPES + 1 + 7 + 2


def load_taxibj(filenames):
    # Accept a single file or a list of yearly files (BJ13, BJ14, BJ15, BJ16)
    if isinstance(filenames, str):
        filenames = [filenames]

    all_data, all_dates = [], []
    for filename in filenames:
        # Load both the datapoints and the associated date of each point
        with h5py.File(filename, "r") as f:
            all_data.append(np.array(f["data"], dtype=np.float32))
            all_dates.append(np.array(f["date"]))

    data = np.concatenate(all_data, axis=0)
    dates = np.concatenate(all_dates, axis=0)

    # Keep everything in chronological order so a sequential split stays a time split
    order = np.argsort([parse_date(d) for d in dates], kind="stable")
    return data[order], dates[order]


def parse_date(value):
    # Convert bytes to string
    date = value.decode() if isinstance(value, bytes) else str(int(value))

    # Date is of the format YYYYMMDDTT, with TT between 01-48
    # Convert the raw date to a datetime object
    day = datetime.strptime(date[:8], "%Y%m%d")

    # Add the time to the datetime object
    slot = int(date[8:])
    timestamp = day + timedelta(minutes=(slot - 1) * 30)

    return timestamp


def load_external_data(weather_file, holiday_file):
    # Load all meteorological information, not just temperature
    with h5py.File(weather_file, "r") as f:
        dates = np.array(f["date"])
        temperature = np.array(f["Temperature"], dtype=np.float32)
        wind_speed = np.array(f["WindSpeed"], dtype=np.float32)
        weather_type = np.array(f["Weather"], dtype=np.float32)  # [N, 17] one-hot

    # Map each meteorological timestamp to [temperature, wind speed, weather one-hot...]
    weather = {
        parse_date(date): np.concatenate(([temp, wind], wtype)).astype(np.float32)
        for date, temp, wind, wtype in zip(dates, temperature, wind_speed, weather_type)
    }

    # Load holiday information (skip empty lines)
    with open(holiday_file, "r") as f:
        holidays = {
            datetime.strptime(line.strip(), "%Y%m%d").date()
            for line in f
            if line.strip()
        }

    return weather, holidays


class TaxiBJDataset(Dataset):

    def __init__(self, data, dates, weather, holidays, t_params=(5, 3, 3), hour_range=(6, 23)):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.t_params = t_params

        self.weather = weather
        self.holidays = holidays

        # Map each date to an actual datetime timestamp
        self.timestamps = [parse_date(d) for d in dates]

        # Create a mapping
        self.timestamp_to_index = {
            timestamp: i
            for i, timestamp in enumerate(self.timestamps)
        }

        # Store each sample. Each sample consists of a fixed number of:
        # - close points: timestamps before the current timestamp
        # - period points: days before the current day
        # - trend points: weeks before the current week
        self.samples = []
        external = []

        lc, lp, lt = t_params

        # Generate valid training samples
        # The model needs three input tensors: closeness, period and trend
        for i, timestamp in enumerate(self.timestamps):

            # Only use target timestamps within the chosen hours (default 06:00 - 23:59)
            if hour_range is not None and not (hour_range[0] <= timestamp.hour <= hour_range[1]):
                continue

            # Fill the closeness tensor with x previous timestamps
            closeness = [
                timestamp - timedelta(minutes=30 * j)
                for j in range(lc, 0, -1)
            ]

            # Fill the period tensor with y previous days
            period = [
                timestamp - timedelta(days=j)
                for j in range(lp, 0, -1)
            ]

            # Fill the trend tensor with z previous weeks
            trend = [
                timestamp - timedelta(weeks=j)
                for j in range(lt, 0, -1)
            ]

            # Only combinations where no data is missing are allowed
            # According to the dataset Github, 7.2% of slots is missing
            required = closeness + period + trend

            if not all(
                t in self.timestamp_to_index
                for t in required
            ):
                continue

            # Meteorology comes from the previous slot: the weather at the target
            # time itself is not known yet when the prediction is made
            weather_time = timestamp - timedelta(minutes=30)
            if weather_time not in self.weather:
                continue

            # Map each timestamp in the tensor to an index
            close_indices = [self.timestamp_to_index[t] for t in closeness]
            period_indices = [self.timestamp_to_index[t] for t in period]
            trend_indices = [self.timestamp_to_index[t] for t in trend]

            # Store samples, and give each sample an own index -> this is the current/target timestep
            self.samples.append((
                close_indices,
                period_indices,
                trend_indices,
                i
            ))
            external.append(self._external_features(timestamp, self.weather[weather_time]))

        # Raw (unnormalised) external features, one row per sample
        self.external = torch.tensor(np.stack(external), dtype=torch.float32)

        # Normalisation statistics, set by fit_normalization() on the training split
        self.flow_min = None
        self.flow_max = None
        self.ext_mean = None
        self.ext_std = None

    def _external_features(self, target_timestamp, meteorology):
        # Calendar information is known in advance, so it comes from the target slot
        holiday = float(target_timestamp.date() in self.holidays)

        day_of_week = np.zeros(7, dtype=np.float32)
        day_of_week[target_timestamp.weekday()] = 1.0

        # Encode time of day on a circle so 23:30 and 00:00 are close together
        minutes = target_timestamp.hour * 60 + target_timestamp.minute
        angle = 2 * np.pi * minutes / (24 * 60)
        time_of_day = np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)

        # meteorology = [temperature, wind speed, weather one-hot (17)]
        return np.concatenate((meteorology, [holiday], day_of_week, time_of_day)).astype(np.float32)

    def fit_normalization(self, sample_indices):
        # Compute scaling statistics on the training samples only, to avoid leaking
        # information from the validation and test periods
        sample_indices = list(sample_indices)

        frame_indices = set()
        for k in sample_indices:
            close_idx, period_idx, trend_idx, target_idx = self.samples[k]
            frame_indices.update(close_idx)
            frame_indices.update(period_idx)
            frame_indices.update(trend_idx)
            frame_indices.add(target_idx)

        frames = self.data[sorted(frame_indices)]
        self.flow_min = frames.min().item()
        self.flow_max = frames.max().item()

        # Standardise temperature and wind speed; leave one-hot and cyclic features as they are
        continuous = self.external[sample_indices, :2]
        self.ext_mean = torch.zeros(EXTERNAL_DIM)
        self.ext_std = torch.ones(EXTERNAL_DIM)
        self.ext_mean[:2] = continuous.mean(dim=0)
        self.ext_std[:2] = continuous.std(dim=0).clamp_min(1e-6)

    def scale_flow(self, x):
        # Min-max scale crowd flows to [-1, 1], as in ST-ResNet / DeepLGR
        return 2.0 * (x - self.flow_min) / (self.flow_max - self.flow_min) - 1.0

    def inverse_scale_flow(self, x):
        # Map scaled values back to the original flow counts
        return (x + 1.0) / 2.0 * (self.flow_max - self.flow_min) + self.flow_min

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self.flow_min is None:
            raise RuntimeError("Call fit_normalization() on the training indices before using the dataset.")

        # Retrieve the index of each part of the training sample
        close_idx, period_idx, trend_idx, target_idx = self.samples[index]

        # Normalised external features
        external = (self.external[index] - self.ext_mean) / self.ext_std

        # Find the corresponding datapoints and label, scaled to [-1, 1]
        closeness = self.scale_flow(self.data[close_idx])
        period = self.scale_flow(self.data[period_idx])
        trend = self.scale_flow(self.data[trend_idx])
        target = self.scale_flow(self.data[target_idx])

        # Convert [steps, channels, H, W]
        # into [channels * steps, H, W]
        closeness = closeness.flatten(0, 1)
        period = period.flatten(0, 1)
        trend = trend.flatten(0, 1)

        return closeness, period, trend, external, target

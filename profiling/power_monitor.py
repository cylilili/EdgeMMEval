"""Shared Jetson and Raspberry Pi power sampling, with no model dependency.

create_monitor(source, output) provides the same context-managed interface on both
hosts: baseline(), measure(), summary() and read_power(). Sampling runs in a fresh
interpreter; interpolation, gap validation and raw CSV formats retain the existing
protocol. Device measurement boundaries remain distinct in metadata.
"""
import argparse
import bisect
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def read_optional(path):
    """Read an optional sensor/context file, returning None if it is unavailable."""
    try:
        return path.read_text().strip()
    except OSError:
        return None


def find_vdd_in(root=Path('/sys/class/hwmon')):
    """Locate exactly one INA3221 VDD_IN voltage/current pair without reconfiguring it."""
    matches = []
    for hwmon in root.glob('hwmon*'):
        if read_optional(hwmon / 'name') != 'ina3221':
            continue
        for label in hwmon.glob('in[123]_label'):
            if read_optional(label) == 'VDD_IN':
                channel = label.name[2:-6]
                matches.append((hwmon / f'in{channel}_input', hwmon / f'curr{channel}_input'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected one INA3221 VDD_IN rail, found {len(matches)}')
    return matches[0]


def describe(values):
    """Summarize valid observations using sample SD and nearest-rank P90."""
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                p90=sorted(values)[math.ceil(0.9 * len(values)) - 1],
                min=min(values), max=max(values),
                std=statistics.stdev(values) if len(values) > 1 else 0.0)


def integrate(samples, start, end, max_gap):
    """Integrate timestamped watts with interpolated boundaries, never extrapolate."""
    if end <= start:
        raise ValueError('Power measurement interval must be positive')
    result = dict(start_perf_counter_s=start, end_perf_counter_s=end,
                  valid=False, energy_j=None, mean_power_w=None, sampled_peak_power_w=None)
    times = [s[0] for s in samples]
    left = bisect.bisect_right(times, start) - 1
    right = bisect.bisect_left(times, end)
    if left < 0 or right >= len(samples):
        return dict(result, reason='Samples do not bracket the request')
    window = samples[left:right + 1]
    gaps = [b[0] - a[0] for a, b in zip(window, window[1:])]
    inside = [p for t, p in window if start <= t <= end]
    result.update(sample_count=len(inside), max_sample_gap_s=max(gaps, default=0.0))
    if not inside or any(g <= 0 or g > max_gap for g in gaps):
        return dict(result, reason='Insufficient samples or excessive sampling gap')
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(window, window[1:]):
        lo, hi = max(t0, start), min(t1, end)
        if hi <= lo:
            continue
        plo = p0 + (p1 - p0) * (lo - t0) / (t1 - t0)
        phi = p0 + (p1 - p0) * (hi - t0) / (t1 - t0)
        energy += (plo + phi) * 0.5 * (hi - lo)
    return dict(result, valid=True, energy_j=energy,
                mean_power_w=energy / (end - start), sampled_peak_power_w=max(inside))


def actual_cadence(samples, start, end, requested_interval_s):
    """Describe observed polling gaps inside a window, independent of sensor bandwidth."""
    times = [s[0] for s in samples]
    inside = times[bisect.bisect_left(times, start):bisect.bisect_right(times, end)]
    gaps = [b-a for a,b in zip(inside, inside[1:])]
    if any(g <= 0 for g in gaps):
        raise ValueError('Nonmonotonic power sample clock')
    return {
        'requested_interval_ms': requested_interval_s * 1000,
        'actual_median_interval_ms': statistics.median(gaps) * 1000 if gaps else None,
        'actual_p90_interval_ms': sorted(gaps)[math.ceil(.9 * len(gaps))-1] * 1000 if gaps else None,
        'actual_max_interval_ms': max(gaps) * 1000 if gaps else None,
        'observed_sample_rate_hz': (len(inside)-1)/(inside[-1]-inside[0]) if len(inside)>1 else None,
        'cadence_note': 'Observed polling cadence only; not independent sensor update rate or analog bandwidth.',
    }


def configure_monitor(monitor, *, minimum_gap_s=0.0, record_cadence=False):
    """Select campaign gap/cadence policy while retaining the original sensor backend."""
    monitor.minimum_gap_s = minimum_gap_s
    monitor.record_cadence = record_cadence
    monitor.metadata['invalid_gap_threshold_s'] = max(minimum_gap_s, 5 * monitor.interval)
    return monitor


def parse_pmic(text):
    """Pair each current channel with its voltage; never use EXT5V as total power."""
    volts, amps = {}, {}
    pattern = r"\s*(\S+)\s+(current|volt)\(\d+\)=([-+0-9.eE]+)([AV])\s*"
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(pattern, line)
        if not match:
            raise ValueError(f'Unrecognized PMIC reading: {line}')
        name, kind, value, unit = match.groups()
        expected = 'A' if kind == 'current' else 'V'
        if unit != expected or not name.endswith('_' + expected):
            raise ValueError(f'Unexpected PMIC unit/channel: {line}')
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid PMIC reading: {line}')
        readings = amps if kind == 'current' else volts
        rail = name[:-2]
        if rail in readings:
            raise ValueError(f'Duplicate PMIC channel: {name}')
        readings[rail] = value
    if not amps or amps.keys() - volts.keys():
        raise ValueError('Missing PMIC current channels or matching voltage channels')
    if any(volts[rail] <= 0 for rail in amps):
        raise ValueError('Nonpositive voltage for a monitored PMIC rail')
    power = sum(volts[rail] * current for rail, current in amps.items())
    return volts, amps, power


def read_pmic():
    """Read and validate PMIC ADC channels through vcgencmd without changing settings."""
    result = subprocess.run(['vcgencmd', 'pmic_read_adc'], capture_output=True,
                            text=True, timeout=3, check=True)
    return parse_pmic(result.stdout)


def sample_jetson(voltage, current, interval, parent_pid):
    """Run outside the inference interpreter; CSV is the durable sample stream."""
    temperatures = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
    writer = csv.writer(sys.stdout)
    writer.writerow(['perf_counter_s', 'unix_time_s', 'voltage_mv', 'current_ma',
                     'power_w', 'read_duration_s', 'max_temperature_c'])
    while os.getppid() == parent_pid:
        before = time.perf_counter()
        voltage_mv = int(voltage.read_text())
        current_ma = int(current.read_text())
        after = time.perf_counter()
        if voltage_mv <= 0 or current_ma < 0:
            raise ValueError('Invalid VDD_IN voltage/current reading')
        temperatures_c = [float(v) / 1000 for p in temperatures
                          if (v := read_optional(p)) is not None]
        writer.writerow([(before + after) / 2, time.time(), voltage_mv, current_ma,
                         voltage_mv * current_ma / 1e6, after - before,
                         max(temperatures_c) if temperatures_c else ''])
        sys.stdout.flush()
        # Avoid accumulating read overhead or issuing catch-up bursts.
        time.sleep(max(0.0, interval - (time.perf_counter() - before)))


def sample_rpi(interval, parent_pid, expected_rails):
    """Run outside the inference interpreter; preserve all raw ADC readings in CSV."""
    temperatures = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
    writer = csv.writer(sys.stdout)
    writer.writerow(['perf_counter_s', 'unix_time_s', 'rail_voltages_v_json',
                     'rail_currents_a_json', 'power_w', 'read_duration_s', 'max_temperature_c'])
    while os.getppid() == parent_pid:
        before = time.perf_counter()
        volts, amps, watts = read_pmic()
        after = time.perf_counter()
        if sorted(amps) != expected_rails:
            raise RuntimeError('PMIC channel set changed during sampling')
        temperatures_c = [float(v) / 1000 for p in temperatures
                          if (v := read_optional(p)) is not None]
        writer.writerow([(before + after) / 2, time.time(),
                         json.dumps(volts, sort_keys=True), json.dumps(amps, sort_keys=True),
                         watts, after - before, max(temperatures_c) if temperatures_c else ''])
        sys.stdout.flush()
        time.sleep(max(0.0, interval - (time.perf_counter() - before)))


class _PowerMonitor:
    """Share stream lifecycle, request integration, idle baselines and summaries."""

    minimum_gap_s = 0.0
    record_cadence = False

    def __enter__(self):
        """Create a new raw CSV and wait for the independent sampler to become ready."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('x', newline='')
        try:
            self.process = subprocess.Popen(
                self._sampler_command(), stdout=self.file,
                stderr=subprocess.PIPE, text=True,
            )
            self.reader = self.path.open(newline='')
            self.wait_until(time.perf_counter())
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        """Stop and reap the sampler, then close its stream and durable CSV."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stderr.close()
        if self.reader is not None:
            self.reader.close()
        self.file.close()

    def read_samples(self):
        """Consume complete CSV rows, retaining a partial final row for the next read."""
        # Called only outside timed inference; tolerate a concurrent partial write.
        while True:
            position = self.reader.tell()
            line = self.reader.readline()
            if not line:
                break
            if not line.endswith('\n'):
                self.reader.seek(position)
                break
            row = next(csv.reader([line]))
            if row[0] != 'perf_counter_s':
                self.samples.append((float(row[0]), float(row[4])))

    def wait_until(self, end):
        """Wait outside request timing for a sample that brackets the request end."""
        deadline = time.perf_counter() + max(5.0, 5 * self.interval)
        while True:
            self.read_samples()
            if self.process.poll() is not None:
                error = self.process.stderr.read().strip()
                raise RuntimeError(f'Power sampler stopped: {error}')
            if self.samples and self.samples[-1][0] >= end:
                return
            if time.perf_counter() >= deadline:
                raise RuntimeError('Power sampler timed out')
            time.sleep(min(0.01, self.interval))

    def measure(self, start, end):
        """Integrate a bracketed request window and subtract valid loaded-idle energy."""
        # Waiting occurs after the latency timer stops, to obtain a bracketing sample.
        self.wait_until(end)
        result = integrate(self.samples, start, end, max(self.minimum_gap_s, 5 * self.interval))
        if self.record_cadence:
            result.update(actual_cadence(self.samples, start, end, self.interval))
        if self.idle is not None and self.idle['valid'] and result['valid']:
            result['incremental_energy_j'] = result['energy_j'] - self.idle['mean_power_w'] * (end - start)
        return result

    def baseline(self, seconds):
        """Record loaded-model idle power without changing the sampling interval."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Idle baseline duration must be finite and nonnegative')
        if seconds:
            print(f'Recording loaded-idle power for {seconds:g}s...', flush=True)
            start = time.perf_counter()
            time.sleep(seconds)
            self.idle = self.measure(start, time.perf_counter())
        self.metadata['loaded_idle'] = self.idle

    def summary(self, images):
        """Summarize valid request energies and report invalid observations separately."""
        valid = [r['power'] for r in images if r['power']['valid']]
        result = dict(count=len(images), valid_count=len(valid), invalid_count=len(images) - len(valid),
                      std_definition='Sample standard deviation', p90_definition='Nearest rank')
        for key in ('energy_j', 'mean_power_w', 'sampled_peak_power_w', 'incremental_energy_j'):
            values = [r[key] for r in valid if key in r]
            if values:
                result[key] = describe(values)
        if valid:
            result['time_weighted_mean_power_w'] = sum(r['energy_j'] for r in valid) / sum(
                r['end_perf_counter_s'] - r['start_perf_counter_s'] for r in valid)
        return result


class JetsonPower(_PowerMonitor):
    """Read INA3221 VDD_IN module input power; this is not wall power."""

    def __init__(self, output, interval_ms=100.0, hwmon_root=Path('/sys/class/hwmon')):
        """Discover the device sensor and record its boundary; sampling starts on context entry."""
        if not math.isfinite(interval_ms) or interval_ms <= 0:
            raise ValueError('Power sampling interval must be finite and positive')
        self.voltage, self.current = find_vdd_in(hwmon_root)
        self.interval = interval_ms / 1000
        self.path = Path(output).with_suffix('.power.csv')
        self.samples = []
        self.process = None
        self.reader = None
        self.idle = None
        self.temperatures = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
        self.metadata = dict(
            sampler='Independent Python subprocess; no inference-thread sampling',
            source='INA3221 VDD_IN', boundary='Jetson module input; not whole-board or wall power',
            raw_csv=str(self.path.resolve()), requested_interval_ms=interval_ms,
            sensor_update_interval_ms=read_optional(self.voltage.parent / 'update_interval'),
            sensor_averaging_samples=read_optional(self.voltage.parent / 'samples'),
            voltage_path=str(self.voltage), current_path=str(self.current),
            integration='Trapezoidal integration with linearly interpolated request boundaries',
            clock='time.perf_counter (same clock as latency)',
            units='in_input: mV; curr_input: mA; power_w = mV * mA / 1e6',
            scope='Request energy includes preprocessing and decoding; excludes load, warm-up and output writes',
            invalid_gap_threshold_s=5 * self.interval,
            thermal_sources={str(p): read_optional(p.parent / 'type') for p in self.temperatures},
            cpu_governors={str(p): read_optional(p) for p in Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor')},
        )
        try:
            query = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5)
            self.metadata['nvpmodel'] = (query.stdout + query.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.metadata['nvpmodel'] = str(exc)

    def _sampler_command(self):
        """Launch this module's Jetson sampler with the discovered sensor paths."""
        return [sys.executable, '-u', str(Path(__file__).resolve()), '--sample', 'jetson',
                str(self.voltage), str(self.current), str(self.interval), str(os.getpid())]

    def read_power(self):
        """Read one instantaneous VDD_IN voltage/current observation as watts."""
        voltage_mv, current_ma = int(self.voltage.read_text()), int(self.current.read_text())
        if voltage_mv <= 0 or current_ma < 0:
            raise ValueError('Invalid VDD_IN voltage/current reading')
        return voltage_mv * current_ma / 1e6


class RPiPower(_PowerMonitor):
    """Read the uncalibrated sum of monitored PMIC rail output powers."""

    def __init__(self, output, interval_ms=100.0):
        """Discover the device sensor and record its boundary; sampling starts on context entry."""
        if not math.isfinite(interval_ms) or interval_ms <= 0:
            raise ValueError('Power sampling interval must be finite and positive')
        volts, amps, _ = read_pmic()
        self.rails = sorted(amps)
        self.interval = interval_ms / 1000
        self.path = Path(output).with_suffix('.power.csv')
        self.samples = []
        self.process = None
        self.reader = None
        self.idle = None
        self.temperatures = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
        self.metadata = dict(
            sampler='Independent Python subprocess; no inference-thread sampling',
            source='vcgencmd pmic_read_adc',
            boundary='Sum of monitored PMIC rail output powers; not whole-board input or wall power',
            calibrated=False,
            limitations='Excludes unmonitored loads and converter losses; no external-meter calibration',
            included_rails=self.rails,
            voltage_only_channels=sorted(volts.keys() - amps.keys()),
            raw_csv=str(self.path.resolve()), requested_interval_ms=interval_ms,
            sensor_update_interval_ms=None,
            integration='Trapezoidal integration with linearly interpolated request boundaries',
            clock='time.perf_counter (same clock as latency)',
            units='Voltage: V; current: A; power_w = sum(V_rail * I_rail)',
            scope='Request energy includes preprocessing and decoding; excludes load, warm-up and output writes',
            invalid_gap_threshold_s=5 * self.interval,
            thermal_sources={str(p): read_optional(p.parent / 'type') for p in self.temperatures},
            cpu_governors={str(p): read_optional(p) for p in Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor')},
        )
        for command in ('version', 'get_throttled'):
            try:
                query = subprocess.run(['vcgencmd', command], capture_output=True, text=True, timeout=3)
                self.metadata[command + '_at_start'] = (query.stdout + query.stderr).strip()
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.metadata[command + '_at_start'] = str(exc)

    def _sampler_command(self):
        """Launch this module's Pi sampler with a fixed monitored-rail set."""
        return [sys.executable, '-u', str(Path(__file__).resolve()), '--sample', 'rpi5',
                str(self.interval), str(os.getpid()), json.dumps(self.rails)]

    def read_power(self):
        """Read one PMIC observation without treating EXT5V as total power."""
        return read_pmic()[2]


def get_monitor_class(source):
    """Select a device backend while preserving a common monitoring interface."""
    try:
        return {'jetson': JetsonPower, 'rpi5': RPiPower}[source]
    except KeyError:
        raise ValueError(f'Unsupported power source: {source}') from None


def create_monitor(source, output, interval_ms=100.0, **kwargs):
    """Create a read-only monitor; enter its context to start raw CSV sampling."""
    return get_monitor_class(source)(output, interval_ms, **kwargs)


def main(argv=None):
    """Dispatch internal sampler subprocesses or perform a read-only sensor check."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:2] == ['--sample', 'jetson']:
        sample_jetson(Path(argv[2]), Path(argv[3]), float(argv[4]), int(argv[5]))
        return
    if argv[:2] == ['--sample', 'rpi5']:
        sample_rpi(float(argv[2]), int(argv[3]), json.loads(argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['jetson', 'rpi5'], required=True)
    args = parser.parse_args(argv)
    monitor = create_monitor(args.source, Path('check.json'))
    print(json.dumps(monitor.metadata, indent=2))
    print(f'Power at the recorded measurement boundary: {monitor.read_power():.3f} W')


if __name__ == '__main__':
    main()

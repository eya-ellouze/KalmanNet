import torch
import numpy as np

class Trader:
    def __init__(self,
                 velocity_threshold_pct=0.01,
                 acceleration_threshold_pct=0.0,
                 max_position=0.2,
                 hold_periods=None,
                 device=None,
                 volatility_adjustment=True,
                 vel_smooth_window=3,
                 acc_smooth_window=3,
                 confirm_periods=2,
                 cooldown_periods=3,
                 adx_period=14,
                 adx_threshold=25.0,
                 bb_period=20,
                 bb_std=2.0,
                 rsi_period=14,
                 use_adx=True,
                 trend_size_cap=2.0):
        self.velocity_threshold_pct = float(velocity_threshold_pct)
        self.acceleration_threshold_pct = float(acceleration_threshold_pct)
        self.max_position = float(max_position)
        self.hold_periods = None if hold_periods is None else int(hold_periods)
        self.device = device
        self.volatility_adjustment = bool(volatility_adjustment)
        self.vel_smooth_window = max(1, int(vel_smooth_window))
        self.acc_smooth_window = max(1, int(acc_smooth_window))
        self.confirm_periods = int(confirm_periods)
        self.cooldown_periods = int(cooldown_periods)
        self.adx_period = max(2, int(adx_period))
        self.adx_threshold = float(adx_threshold)
        self.bb_period = int(bb_period)
        self.bb_std = float(bb_std)
        self.rsi_period = int(rsi_period)
        self.use_adx = bool(use_adx)
        self.trend_size_cap = float(trend_size_cap)

        self.current_position = 0.0
        self.periods_held = 0
        self.price_history = []
        self.recent_volatility = 1.0

        self.vel_history = []
        self.acc_history = []
        self.entry_confirm_count = 0
        self.cooldown_counter = 0

        self.dm_plus_history = []
        self.dm_minus_history = []
        self.tr_history = []
        self.smoothed_tr = None
        self.smoothed_plus = None
        self.smoothed_minus = None
        self.adx = None
        self.dx_history_for_init = []

    def _as_float(self, x):
        if isinstance(x, torch.Tensor):
            return float(x.cpu().detach().reshape(-1)[0])
        return float(np.array(x).reshape(-1)[0])

    def _update_price_hist(self, price):
        self.price_history.append(price)
        maxh = max(200, self.adx_period * 3, self.vel_smooth_window + 5, self.bb_period, self.rsi_period)
        if len(self.price_history) > maxh:
            self.price_history = self.price_history[-maxh:]

    def _update_vol(self):
        if len(self.price_history) >= 2:
            price_array = np.array(self.price_history)
            returns = np.diff(price_array) / (price_array[:-1] + 1e-12)
            window = min(len(returns), max(10, self.adx_period))
            self.recent_volatility = max(1e-6, float(np.std(returns[-window:])))
        else:
            self.recent_volatility = 1.0

    def _smooth_series_tail(self, series, window):
        if window <= 1:
            return series[-1] if series else 0.0
        n = min(len(series), window)
        if n == 0:
            return 0.0
        return float(np.mean(series[-n:]))

    # --- Bollinger Bands ---
    def _compute_bollinger_bands(self):
        if len(self.price_history) < self.bb_period:
            return None, None, None
        window_prices = np.array(self.price_history[-self.bb_period:])
        ma = np.mean(window_prices)
        std = np.std(window_prices)
        upper = ma + self.bb_std * std
        lower = ma - self.bb_std * std
        return float(upper), float(ma), float(lower)

    # --- RSI ---
    def _compute_rsi(self):
        if len(self.price_history) < self.rsi_period + 1:
            return None
        prices = np.array(self.price_history[-(self.rsi_period + 1):])
        deltas = np.diff(prices)
        ups = np.maximum(deltas, 0)
        downs = -np.minimum(deltas, 0)
        avg_up = np.mean(ups)
        avg_down = np.mean(downs)
        if avg_down == 0:
            return 100.0
        rs = avg_up / avg_down
        rsi = 100 - (100 / (1 + rs))
        return float(rsi)

    # --- ADX & DI ---
    def _append_dm_tr(self):
        if len(self.price_history) < 2:
            return
        prev = self.price_history[-2]
        curr = self.price_history[-1]
        up = curr - prev
        down = prev - curr
        dm_plus = up if up > 0 else 0.0
        dm_minus = down if down > 0 else 0.0
        tr = abs(curr - prev)
        self.dm_plus_history.append(dm_plus)
        self.dm_minus_history.append(dm_minus)
        self.tr_history.append(tr)
        maxh = max(self.adx_period * 5, 200)
        if len(self.dm_plus_history) > maxh:
            self.dm_plus_history = self.dm_plus_history[-maxh:]
            self.dm_minus_history = self.dm_minus_history[-maxh:]
            self.tr_history = self.tr_history[-maxh:]

        n = self.adx_period
        if self.smoothed_tr is None and len(self.tr_history) >= n:
            self.smoothed_tr = float(sum(self.tr_history[-n:]))
            self.smoothed_plus = float(sum(self.dm_plus_history[-n:]))
            self.smoothed_minus = float(sum(self.dm_minus_history[-n:]))
            di_plus = 100.0 * (self.smoothed_plus / (self.smoothed_tr + 1e-12))
            di_minus = 100.0 * (self.smoothed_minus / (self.smoothed_tr + 1e-12))
            dx = 100.0 * (abs(di_plus - di_minus) / (di_plus + di_minus + 1e-12))
            self.dx_history_for_init.append(dx)
            if len(self.dx_history_for_init) >= n:
                self.adx = float(np.mean(self.dx_history_for_init[-n:]))
                self.dx_history_for_init = []
        elif self.smoothed_tr is not None:
            self.smoothed_tr = (self.smoothed_tr * (n - 1) + self.tr_history[-1]) / n
            self.smoothed_plus = (self.smoothed_plus * (n - 1) + self.dm_plus_history[-1]) / n
            self.smoothed_minus = (self.smoothed_minus * (n - 1) + self.dm_minus_history[-1]) / n
            di_plus = 100.0 * (self.smoothed_plus / (self.smoothed_tr + 1e-12))
            di_minus = 100.0 * (self.smoothed_minus / (self.smoothed_tr + 1e-12))
            dx = 100.0 * (abs(di_plus - di_minus) / (di_plus + di_minus + 1e-12))
            if self.adx is None:
                self.dx_history_for_init.append(dx)
                if len(self.dx_history_for_init) >= n:
                    self.adx = float(np.mean(self.dx_history_for_init[-n:]))
                    self.dx_history_for_init = []
            else:
                self.adx = (self.adx * (n - 1) + dx) / n

    def _get_di_values(self):
        if self.smoothed_tr is None or self.smoothed_tr <= 0:
            return 0.0, 0.0
        di_plus = 100.0 * (self.smoothed_plus / (self.smoothed_tr + 1e-12))
        di_minus = 100.0 * (self.smoothed_minus / (self.smoothed_tr + 1e-12))
        return float(di_plus), float(di_minus)

    # --- Main step ---
    def step(self, state_vector, current_pos=None):
        if current_pos is not None:
            self.current_position = self._as_float(current_pos)

        price = self._as_float(state_vector[0])
        raw_velocity = self._as_float(state_vector[1])
        raw_acceleration = self._as_float(state_vector[2])

        self._update_price_hist(price)
        self._update_vol()

        self.vel_history.append(raw_velocity)
        self.acc_history.append(raw_acceleration)
        if len(self.vel_history) > 500:
            self.vel_history = self.vel_history[-500:]
            self.acc_history = self.acc_history[-500:]

        vel_smoothed = self._smooth_series_tail(self.vel_history, self.vel_smooth_window)
        acc_smoothed = self._smooth_series_tail(self.acc_history, self.acc_smooth_window)

        self._append_dm_tr()
        di_plus, di_minus = self._get_di_values()
        adx_val = float(self.adx) if self.adx is not None else 0.0

        upper_bb, mid_bb, lower_bb = self._compute_bollinger_bands()
        rsi_val = self._compute_rsi()

        v_th, a_th = self.velocity_threshold_pct, self.acceleration_threshold_pct
        if self.volatility_adjustment:
            vol_mul = max(0.5, min(2.0, self.recent_volatility / 0.02))
            v_th *= vol_mul
            a_th *= vol_mul

        vel_z = vel_smoothed / (self.recent_volatility + 1e-12)
        acc_z = acc_smoothed / (self.recent_volatility + 1e-12)

        trend_strength = 1.0
        if self.use_adx and adx_val > 0:
            trend_strength = min(self.trend_size_cap, max(0.0, (adx_val / (self.adx_threshold + 1e-12))))
        position_target = self.max_position * trend_strength

        new_position = self.current_position
        signal = 'Hold'

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        if abs(self.current_position) < 1e-12:
            buy_cond = (vel_z > (v_th / max(1e-6, self.recent_volatility))) and (acc_z > (a_th / max(1e-6, self.recent_volatility)))
            sell_cond = (vel_z < -(v_th / max(1e-6, self.recent_volatility))) and (acc_z < -(a_th / max(1e-6, self.recent_volatility)))

            # ADX filter
            if self.use_adx:
                buy_cond = buy_cond and (adx_val >= self.adx_threshold) and (di_plus > di_minus)
                sell_cond = sell_cond and (adx_val >= self.adx_threshold) and (di_minus > di_plus)

            # Optional BB/RSI filters (example)
            if upper_bb is not None and lower_bb is not None:
                buy_cond = buy_cond and (price < lower_bb)  # price near lower BB
                sell_cond = sell_cond and (price > upper_bb)  # price near upper BB

            if rsi_val is not None:
                buy_cond = buy_cond and (rsi_val < 30)
                sell_cond = sell_cond and (rsi_val > 70)

            if self.cooldown_counter == 0:
                if buy_cond:
                    self.entry_confirm_count += 1
                    if self.entry_confirm_count >= self.confirm_periods:
                        new_position = float(position_target)
                        signal = 'Buy'
                        self.periods_held = 0
                        self.entry_confirm_count = 0
                        self.cooldown_counter = self.cooldown_periods
                elif sell_cond:
                    self.entry_confirm_count += 1
                    if self.entry_confirm_count >= self.confirm_periods:
                        new_position = -float(position_target)
                        signal = 'Sell'
                        self.periods_held = 0
                        self.entry_confirm_count = 0
                        self.cooldown_counter = self.cooldown_periods
                else:
                    self.entry_confirm_count = 0
            else:
                self.entry_confirm_count = 0
        else:
            if self.hold_periods is not None and self.periods_held < self.hold_periods:
                self.periods_held += 1
                signal = 'Hold'
            else:
                if self.current_position > 0:
                    exit_cond = (vel_z < 0) or (self.use_adx and (adx_val < self.adx_threshold or di_plus < di_minus))
                    if exit_cond:
                        new_position = 0.0
                        signal = 'Exit_Long'
                        self.cooldown_counter = self.cooldown_periods
                elif self.current_position < 0:
                    exit_cond = (vel_z > 0) or (self.use_adx and (adx_val < self.adx_threshold or di_minus < di_plus))
                    if exit_cond:
                        new_position = 0.0
                        signal = 'Exit_Short'
                        self.cooldown_counter = self.cooldown_periods

        self.current_position = float(new_position)
        pos_tensor = torch.tensor(self.current_position, dtype=torch.float32, device=self.device if self.device else None)

        info = {
            'signal': signal,
            'price': price,
            'vel_smoothed': vel_smoothed,
            'acc_smoothed': acc_smoothed,
            'vel_z': vel_z,
            'acc_z': acc_z,
            'v_threshold': v_th,
            'a_threshold': a_th,
            'periods_held': self.periods_held,
            'recent_volatility': getattr(self, 'recent_volatility', 1.0),
            'adx': adx_val,
            'di_plus': di_plus,
            'di_minus': di_minus,
            'upper_bb': upper_bb,
            'mid_bb': mid_bb,
            'lower_bb': lower_bb,
            'rsi': rsi_val,
            'cooldown_counter': self.cooldown_counter,
            'entry_confirm_count': self.entry_confirm_count
        }

        return pos_tensor, info

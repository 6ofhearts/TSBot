import asyncio
import logging
import math
import os
import csv

from dataclasses import dataclass
from datetime import datetime
from functools import partial
from html import escape
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import FSInputFile, Message
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray
from pandas import Series
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow import keras
from tensorflow.keras import layers
from dotenv import load_dotenv

load_dotenv()  # подхватываем переменные из .env для токена бота


logging.basicConfig(level=logging.INFO)

FORECAST_HORIZON = 30
DATA_LOOKBACK_YEARS = 2
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
keras.utils.set_random_seed(RANDOM_SEED)


@dataclass
class ModelEvaluation:
   
    name: str
    predictions: NDArray[np.float64]  # прогноз на будущие FORECAST_HORIZON дней
    rmse: float
    mape: float
    cv_rmse: float
    cv_mape: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "rmse": self.rmse,
            "mape": self.mape,
            "cv_rmse": self.cv_rmse,
            "cv_mape": self.cv_mape,
        }


class BaseForecastModel:
    # базовый интерфейс модели прогноза

    name: str

    def evaluate(self, series: Series, test_index: pd.DatetimeIndex) -> ModelEvaluation:
       
        raise NotImplementedError


class RandomForestModel(BaseForecastModel):
    # модель на основе RandomForest с лаговыми признаками

    def __init__(self, look_back: int = 10) -> None:
        self.name = "Random Forest"
        self.look_back = look_back

    def evaluate(self, series: Series, test_index: pd.DatetimeIndex) -> ModelEvaluation:
        lagged = build_lagged_features(series, self.look_back)

        # train — всё до последних FORECAST_HORIZON точек,
        # test — последние FORECAST_HORIZON точек
        train_df = lagged.iloc[:-FORECAST_HORIZON]
        test_df = lagged.iloc[-FORECAST_HORIZON:]

        X_train = train_df.drop(columns=["target"])
        y_train = train_df["target"]
        X_test = test_df.drop(columns=["target"])
        y_test = test_df["target"]


        X_train = train_df.drop(columns=["target"])
        y_train = train_df["target"]
        X_test = test_df.drop(columns=["target"])
        y_test = test_df["target"]

        # кросс-валидация по времени для RandomForest
        cv_rmse_list: List[float] = []
        cv_mape_list: List[float] = []

        n_splits = min(3, max(1, len(X_train) // (2 * FORECAST_HORIZON)))
        if n_splits > 1:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                model_cv = RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_SEED,
                )
                model_cv.fit(X_tr, y_tr)
                val_pred = model_cv.predict(X_val)

                cv_rmse_list.append(
                    math.sqrt(mean_squared_error(y_val, val_pred))
                )
                cv_mape_list.append(
                    float(mean_absolute_percentage_error(y_val, val_pred))
                )

            cv_rmse = float(np.mean(cv_rmse_list))
            cv_mape = float(np.mean(cv_mape_list))
        else:
            # если данных мало, кросс-валидация по времени неустойчива — пропускаем
            cv_rmse = float("nan")
            cv_mape = float("nan")

        # обучаем финальную модель на всём train и оцениваем на тесте
        model = RandomForestRegressor(
            n_estimators=400,
            random_state=RANDOM_SEED,
        )
        model.fit(X_train, y_train)
        test_pred = model.predict(X_test)

        rmse = math.sqrt(mean_squared_error(y_test, test_pred))
        mape = float(mean_absolute_percentage_error(y_test, test_pred))

        # прогноз
        future_forecast = iterative_lag_forecast(
            model, series.values, self.look_back, FORECAST_HORIZON
        )

        return ModelEvaluation(
            name=self.name,
            predictions=future_forecast,
            rmse=rmse,
            mape=mape,
            cv_rmse=cv_rmse,
            cv_mape=cv_mape,
        )


class ArimaModel(BaseForecastModel):
    # ARIMA-модель

    def __init__(self, order: tuple[int, int, int] = (5, 1, 0)) -> None:
        self.name = f"ARIMA{order}"
        self.order = order

    def evaluate(self, series: Series, test_index: pd.DatetimeIndex) -> ModelEvaluation:
        horizon = len(test_index)

        train_series = series.iloc[:-horizon]
        test_series = series.iloc[-horizon:]

        # Кросс-валидация по времени для ARIMA
        cv_rmse_list: List[float] = []
        cv_mape_list: List[float] = []

        n_splits = min(3, max(1, len(train_series) // (2 * horizon)))
        if n_splits > 1:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            idx = np.arange(len(train_series))

            for train_idx, val_idx in tscv.split(idx):
                train_part = train_series.iloc[train_idx]
                val_part = train_series.iloc[val_idx]

                try:
                    model_cv = ARIMA(train_part, order=self.order).fit()
                    val_pred = model_cv.forecast(steps=len(val_part))
                except Exception:
                    # ARIMA иногда может не сходиться на маленьких выборках — пропускаем фолд
                    continue

                cv_rmse_list.append(
                    math.sqrt(mean_squared_error(val_part, val_pred))
                )
                cv_mape_list.append(
                    float(mean_absolute_percentage_error(val_part, val_pred))
                )

            if cv_rmse_list:
                cv_rmse = float(np.mean(cv_rmse_list))
                cv_mape = float(np.mean(cv_mape_list))
            else:
                cv_rmse = float("nan")
                cv_mape = float("nan")
        else:
            cv_rmse = float("nan")
            cv_mape = float("nan")

        # финальное обучение на train и тест на последних horizon точках
        model = ARIMA(train_series, order=self.order)
        fitted = model.fit()
        test_pred = fitted.forecast(steps=horizon)

        rmse = math.sqrt(mean_squared_error(test_series, test_pred))
        mape = float(mean_absolute_percentage_error(test_series, test_pred))

        # прогноз 
        future_model = ARIMA(series, order=self.order).fit()
        future_forecast = future_model.forecast(steps=FORECAST_HORIZON).to_numpy()

        return ModelEvaluation(
            name=self.name,
            predictions=future_forecast,
            rmse=rmse,
            mape=mape,
            cv_rmse=cv_rmse,
            cv_mape=cv_mape,
        )


class LstmModel(BaseForecastModel):
    # LSTM-модель на нормализованном временном ряде

    def __init__(self, look_back: int = 15, epochs: int = 30) -> None:
        self.name = "LSTM"
        self.look_back = look_back
        self.epochs = epochs

    def _build_model(self) -> keras.Model:
        model = keras.Sequential(
            [
                layers.Input(shape=(self.look_back, 1)),
                layers.LSTM(64, activation="tanh"),
                layers.Dense(32, activation="relu"),
                layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        return model

    def evaluate(self, series: Series, test_index: pd.DatetimeIndex) -> ModelEvaluation:
        values = series.values.reshape(-1, 1)
        idx = series.index

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(values)

        # строим последовательности + индексы таргета (даты)
        X, y, y_idx = create_sequences_with_index(scaled, idx, self.look_back)

        test_start = test_index[0]

        # всё, что до test_start -> train, всё, что и включая -> test
        train_mask = y_idx < test_start
        test_mask = y_idx >= test_start

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        # если тестовых точек совсем нет — смысла в LSTM нет, падаем
        if X_test.shape[0] == 0:
            raise ValueError("LSTM: недостаточно данных для тестового участка.")


        # кроссс-валидация по времени для LSTM
        # используем TimeSeriesSplit, но чтобы не убить время, на валидационных фолдах обучаем меньше эпох (epochs_cv).
        cv_rmse_list: List[float] = []
        cv_mape_list: List[float] = []

        n_splits = min(3, max(1, X_train.shape[0] // (2 * len(test_index))))
        epochs_cv = max(3, self.epochs // 4) 

        if n_splits > 1:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            for train_idx, val_idx in tscv.split(X_train):
                X_tr, X_val = X_train[train_idx], X_train[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]

                model_cv = self._build_model()
                model_cv.fit(X_tr, y_tr, epochs=epochs_cv, batch_size=32, verbose=0)

                val_pred = model_cv.predict(X_val, verbose=0)
                y_val_inv = scaler.inverse_transform(y_val)
                val_pred_inv = scaler.inverse_transform(val_pred)

                cv_rmse_list.append(
                    math.sqrt(mean_squared_error(y_val_inv, val_pred_inv))
                )
                cv_mape_list.append(
                    float(mean_absolute_percentage_error(y_val_inv, val_pred_inv))
                )

            cv_rmse = float(np.mean(cv_rmse_list))
            cv_mape = float(np.mean(cv_mape_list))
        else:
            cv_rmse = float("nan")
            cv_mape = float("nan")

        # финальное обучение на всём train
        model = self._build_model()
        model.fit(X_train, y_train, epochs=self.epochs, batch_size=32, verbose=0)

        test_pred = model.predict(X_test, verbose=0)
        y_test_inv = scaler.inverse_transform(y_test)
        test_pred_inv = scaler.inverse_transform(test_pred)

        rmse = math.sqrt(mean_squared_error(y_test_inv, test_pred_inv))
        mape = float(mean_absolute_percentage_error(y_test_inv, test_pred_inv))

        # прогноз
        future_forecast_scaled = iterative_lstm_forecast(
            model, scaled, self.look_back, FORECAST_HORIZON
        )
        future_forecast = scaler.inverse_transform(future_forecast_scaled).ravel()

        return ModelEvaluation(
            name=self.name,
            predictions=future_forecast,
            rmse=rmse,
            mape=mape,
            cv_rmse=cv_rmse,
            cv_mape=cv_mape,
        )


class StrategyService:
    # сервис для построения рекомендаций по покупке/продаже акций

    @staticmethod
    def build_recommendations(
        future_dates: pd.DatetimeIndex,
        predictions: NDArray[np.float64],
        investment_amount: float,
    ) -> Tuple[str, float]:
        """
        Стратегия - покупаем в локальных минимумах (цена меньше соседних), продаём в локальных максимумах (цена больше соседних)

        Возвращаем текст с операциями, итоговую условную прибыль относительно исходной суммы
        """
        buy_days, sell_days = find_trade_signals(predictions)

        operations: List[str] = []
        cash = investment_amount
        shares = 0

        for idx, price in enumerate(predictions):
            date = future_dates[idx]

            # покупка в локальном минимуме
            if idx in buy_days and cash > price:
                quantity = math.floor(cash / price)
                if quantity > 0:
                    cash -= quantity * price
                    shares += quantity
                    operations.append(
                        f"{date.date()}: покупка {quantity} шт. по цене {price:.2f} USD"
                    )

            # продажа в локальном максимуме
            elif idx in sell_days and shares > 0:
                cash += shares * price
                operations.append(
                    f"{date.date()}: продажа {shares} шт. по цене {price:.2f} USD"
                )
                shares = 0

        final_value = cash + shares * predictions[-1]
        profit = final_value - investment_amount

        if not operations:
            operations.append(
                "Не найдено ярко выраженных точек для сделок. Рекомендуется держать позицию."
            )

        recommendation_text = "\n".join(operations)
        return recommendation_text, profit


class StockForecastService:
   # основной сервис для построения прогноза и логирования

    def __init__(self, cache_dir: Path | None = None) -> None:
        # путь для артефактов (график)
        self.cache_dir = cache_dir or Path("artifacts")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.plot_path = self.cache_dir / "forecast.png"

        # путь для логов
        self.log_dir = Path("logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # лог с лучшей моделью и итоговой прибылью
        self.log_path = self.log_dir / "forecast_logs.csv"
        # лог со всеми моделями и их метриками
        self.models_log_path = self.log_dir / "models_logs.csv"

        # сервис стратегии (покупка/продажа)
        self.strategy = StrategyService()

        # создаём файлы логов и заголовки, если их ещё нет
        self._ensure_log_header()

    async def build_forecast(
        self,
        ticker: str,
        investment_amount: float,
        user_id: int,
    ) -> Tuple[str, Path]:
        loop = asyncio.get_running_loop()

        # загрузка исторических данных
        data = await loop.run_in_executor(None, self._download_history, ticker)
        series = data["Close"]
        test_index = series.index[-FORECAST_HORIZON:]

        # забиваем модели для оценки
        models: List[BaseForecastModel] = [
            RandomForestModel(),
            ArimaModel(),
            LstmModel(),
        ]

        # оценка модели на одинаковых тестовых участках + кросс-валидация
        evaluations: List[ModelEvaluation] = []
        for model in models:
            try:
                eval_result = await loop.run_in_executor(
                    None, model.evaluate, series, test_index
                )
                evaluations.append(eval_result)
            except Exception:
                logging.exception("Ошибка при обучении модели %s", model.name)

        if not evaluations:
            raise RuntimeError(
                "Не удалось подобрать модель для прогноза. Попробуйте позже или с другим тикером."
            )

        # выбираем победителя среди можделей - сначала минимальный cv_rmse, если он есть,
        # если NaN (нет CV), то смотрим на обычный rmse
        def model_key(m: ModelEvaluation) -> Tuple[float, float]:
            primary = m.cv_rmse if not math.isnan(m.cv_rmse) else m.rmse
            secondary = m.cv_mape if not math.isnan(m.cv_mape) else m.mape
            return primary, secondary

        
        best_model = min(evaluations, key=model_key)

        # единый timestamp для обоих логов
        timestamp = datetime.utcnow().isoformat()


        # cтроим даты будущего прогноза и берём предсказания
        future_dates = self._build_future_dates(data)
        predictions = best_model.predictions

        # cчитаем рекомендации и условную прибыль через StrategyService
        recommendation_text, profit = await loop.run_in_executor(
            None,
            self.strategy.build_recommendations,
            future_dates,
            predictions,
            investment_amount,
        )

        # отрисовка графика
        await loop.run_in_executor(
            None, self._save_plot, data, future_dates, predictions
        )

        # лог результата запроса пользователя
        self._log_request(
            timestamp=timestamp,
            user_id=user_id,
            ticker=ticker,
            investment_amount=investment_amount,
            best_model=best_model,
            profit=profit,
        )

        # лог результатов моделей при запросе
        self._log_models(
            timestamp=timestamp,
            user_id=user_id,
            ticker=ticker,
            investment_amount=investment_amount,
            evaluations=evaluations,
            best_model_name=best_model.name,
        )


        # собираем отчет
        summary = self._format_summary(
            ticker, data, predictions, best_model, recommendation_text, profit
        )
        return summary, self.plot_path

    def _download_history(self, ticker: str) -> pd.DataFrame:
        end_date = datetime.utcnow()
        start_date = end_date - pd.DateOffset(years=DATA_LOOKBACK_YEARS)
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        except Exception as error: 
            raise RuntimeError("Не удалось получить данные с Yahoo Finance. Попробуйте позже.") from error
        if data.empty:
            raise ValueError("Не удалось загрузить данные по указанному тикеру. Проверьте корректность ввода.")
        closing = data[["Close"]].copy()
        closing.index = pd.to_datetime(closing.index)
        closing = closing.asfreq("B").fillna(method="ffill")
        return closing

    def _build_future_dates(self, data: pd.DataFrame) -> pd.DatetimeIndex:
        last_date = data.index[-1]
        freq = pd.infer_freq(data.index) or "B"
        future_dates = pd.date_range(
            last_date + pd.tseries.frequencies.to_offset(freq),
            periods=FORECAST_HORIZON,
            freq=freq,
        )
        return future_dates

    def _save_plot(
        self,
        history: pd.DataFrame,
        future_dates: pd.DatetimeIndex,
        predictions: NDArray[np.float64],
    ) -> None:
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history.index, history["Close"], label="Исторические данные")
        ax.plot(future_dates, predictions, label="Прогноз", linestyle="--")
        ax.set_title("Прогноз стоимости акций на 30 дней")
        ax.set_ylabel("Цена, USD")
        ax.legend()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(self.plot_path)
        plt.close(fig)

    def _log_request(
        self,
        timestamp: str,
        user_id: int,
        ticker: str,
        investment_amount: float,
        best_model: ModelEvaluation,
        profit: float,
    ) -> None:
        # лог с итогами прогноза и лучшей моделью в logs/forecast_logs.csv
        file_exists = self.log_path.exists()

        with self.log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            # если заголовок ещё не написан (например, файл удалили) — восстановим
            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "user_id",
                    "ticker",
                    "investment",
                    "best_model",
                    "rmse",
                    "mape",
                    "cv_rmse",
                    "cv_mape",
                    "profit",
                ])

            writer.writerow([
                timestamp,
                user_id,
                ticker,
                f"{investment_amount:.2f}",
                best_model.name,
                f"{best_model.rmse:.4f}",
                f"{best_model.mape:.4f}",
                f"{best_model.cv_rmse:.4f}" if not math.isnan(best_model.cv_rmse) else "",
                f"{best_model.cv_mape:.4f}" if not math.isnan(best_model.cv_mape) else "",
                f"{profit:.2f}",
            ])
    def _log_models(
        self,
        timestamp: str,
        user_id: int,
        ticker: str,
        investment_amount: float,
        evaluations: List[ModelEvaluation],
        best_model_name: str,
    ) -> None:
        # лог с результатами всех моделей для одного прогноза в logs/models_logs.csv
    
        file_exists = self.models_log_path.exists()

        with self.models_log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            # на случай, если файл удалили — переписываем заголовок
            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "user_id",
                    "ticker",
                    "investment",
                    "model_name",
                    "rmse",
                    "mape",
                    "cv_rmse",
                    "cv_mape",
                    "is_best",
                ])

            for eval_ in evaluations:
                writer.writerow([
                    timestamp,
                    user_id,
                    ticker,
                    f"{investment_amount:.2f}",
                    eval_.name,
                    f"{eval_.rmse:.4f}",
                    f"{eval_.mape:.4f}",
                    f"{eval_.cv_rmse:.4f}" if not math.isnan(eval_.cv_rmse) else "",
                    f"{eval_.cv_mape:.4f}" if not math.isnan(eval_.cv_mape) else "",
                    1 if eval_.name == best_model_name else 0,
                ])


    def _format_summary(
        self,
        ticker: str,
        data: pd.DataFrame,
        predictions: NDArray[np.float64],
        best_model: ModelEvaluation,
        recommendation_text: str,
        profit: float,
    ) -> str:
        current_price = float(data["Close"].iloc[-1])
        final_price = float(predictions[-1])
        delta = final_price - current_price
        delta_pct = (delta / current_price) * 100

        summary_lines = [
            f"<b>Тикер:</b> {escape(ticker.upper())}",
            f"<b>Текущая цена:</b> {current_price:.2f} USD",
            f"<b>Ожидаемая цена через {FORECAST_HORIZON} дней:</b> {final_price:.2f} USD",
            f"<b>Изменение:</b> {delta:+.2f} USD ({delta_pct:+.2f}%)",
            "",
            "<b>Лучшая модель:</b> {name} "
            "(RMSE={rmse:.2f}, MAPE={mape:.2%}, CV_RMSE={cv_rmse:.2f}, CV_MAPE={cv_mape:.2%})".format(
                name=escape(best_model.name),
                rmse=best_model.rmse,
                mape=best_model.mape,
                cv_rmse=best_model.cv_rmse if not math.isnan(best_model.cv_rmse) else float("nan"),
                cv_mape=best_model.cv_mape if not math.isnan(best_model.cv_mape) else float("nan"),
            ),
            "",
            "<b>Рекомендации:</b>",
            escape(recommendation_text),
            "",
            f"<b>Ориентировочная прибыль:</b> {profit:+.2f} USD",
            "<i>Важно: информация приведена исключительно в учебных целях.</i>",
        ]
        return "\n".join(summary_lines)

    def _ensure_log_header(self) -> None:
        # костыль для отсутствующих заголовков в логах

        # лог лучшей модели
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "user_id",
                    "ticker",
                    "investment",
                    "best_model",
                    "rmse",
                    "mape",
                    "cv_rmse",
                    "cv_mape",
                    "profit",
                ])

        # лог всех моделей
        if not hasattr(self, "models_log_path"):
            # на всякий случай, если конструктор не обновился
            self.models_log_path = self.log_path.parent / "models_logs.csv"

        if not self.models_log_path.exists():
            with self.models_log_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "user_id",
                    "ticker",
                    "investment",
                    "model_name",
                    "rmse",
                    "mape",
                    "cv_rmse",
                    "cv_mape",
                    "is_best",  # 1 — лучшая модель, 0 — нет
                ])


# вспомогательные функции для моделей и причина слез
def build_lagged_features(series: Series, look_back: int) -> pd.DataFrame:
    # Строим лаговые признаки для RandomForest, проверяем, что работаем с 1D-массивом значений и, если есть, сохраняем индекс дат
    
    # если пришёл pandas.Series — берём его индекс и значения
    if isinstance(series, pd.Series):
        values = series.to_numpy().reshape(-1)   # (n, ) точно
        index = series.index
    else:
        # если ловим numpy-массив формы (n, 1)
        values = np.asarray(series).reshape(-1)  # выпрямляем в (n, )
        index = None

    df = pd.DataFrame({"target": values}, index=index)

    for lag in range(1, look_back + 1):
        df[f"lag_{lag}"] = df["target"].shift(lag)

    df = df.dropna()
    return df






def iterative_lag_forecast(
    model: RandomForestRegressor,
    history: NDArray[np.float64],
    look_back: int,
    steps: int,
) -> NDArray[np.float64]:

    # приводим историю к 1D-массиву чисел
    history_arr = np.asarray(history).reshape(-1).astype(float)
    history_list = history_arr.tolist()

    predictions: List[float] = []

    for _ in range(steps):
        if len(history_list) < look_back:
            raise ValueError("Недостаточно исторических данных для прогноза.")

        window = history_list[-look_back:]
        features = np.array(window, dtype=float).reshape(1, -1)

        forecast = float(model.predict(features)[0])
        history_list.append(forecast)
        predictions.append(forecast)

    return np.array(predictions, dtype=float)



def create_sequences_with_index(
    data: NDArray[np.float64],
    index: pd.DatetimeIndex,
    look_back: int,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.datetime64]]:
    """
    Для LSTM: собираем окна длиной look_back;
    X[i] — окно значений (look_back шагов),
    y[i] — значение сразу после окна,
    y_idx[i] — дата этой целевой точки
    """
    X, y, y_idx = [], [], []
    for i in range(look_back, len(data)):
        X.append(data[i - look_back : i])
        y.append(data[i])
        y_idx.append(index[i])
    return np.array(X), np.array(y), np.array(y_idx)


def iterative_lstm_forecast(
    model: keras.Model,
    scaled: NDArray[np.float64],
    look_back: int,
    steps: int,
) -> NDArray[np.float64]:
    history = scaled.copy()
    window = history[-look_back:]
    forecasts = []
    current_input = window.reshape(1, look_back, 1)
    for _ in range(steps):
        pred = model.predict(current_input, verbose=0)[0][0]
        forecasts.append(pred)
        window = np.append(window[1:], pred)
        current_input = window.reshape(1, look_back, 1)
    return np.array(forecasts).reshape(-1, 1)


def find_trade_signals(predictions: NDArray[np.float64]) -> Tuple[List[int], List[int]]:
    """
    Находим локальные минимумы и максимумы:
    - точка меньше соседних → сигнал купить
    - точка больше соседних → сигнал продать
    Возвращаем индексы buy_days и sell_days.
    """
    buy_days: List[int] = []
    sell_days: List[int] = []
    for i in range(1, len(predictions) - 1):
        if predictions[i] < predictions[i - 1] and predictions[i] < predictions[i + 1]:
            buy_days.append(i)
        elif predictions[i] > predictions[i - 1] and predictions[i] > predictions[i + 1]:
            sell_days.append(i)
    return buy_days, sell_days


# хендлеры для бота

class ForecastConversation(StatesGroup):
    waiting_for_ticker = State()
    waiting_for_amount = State()


async def start_handler(message: Message, state: FSMContext) -> None:
    await state.set_state(ForecastConversation.waiting_for_ticker)
    await message.answer(
        "Здравствуйте! Пришлите, пожалуйста, тикер компании (например, AAPL)."
    )


def _parse_investment(value: str) -> float:
    normalized = value.replace(",", ".").strip()
    amount = float(normalized)
    if amount <= 0:
        raise ValueError("Сумма должна быть положительной.")
    return amount


async def ticker_handler(message: Message, state: FSMContext) -> None:
    ticker = message.text.strip().upper()
    if not ticker.isalnum():
        await message.answer("Тикер должен содержать только латинские буквы и цифры. Попробуйте снова.")
        return
    await state.update_data(ticker=ticker)
    await state.set_state(ForecastConversation.waiting_for_amount)
    await message.answer("Отлично! Теперь укажите сумму для условной инвестиции в долларах США.")


async def amount_handler(message: Message, state: FSMContext, service: StockForecastService) -> None:
    try:
        amount = _parse_investment(message.text)
    except ValueError as error:
        await message.answer(f"Не удалось распознать сумму: {error}. Попробуйте ещё раз.")
        return

    data = await state.get_data()
    ticker = data.get("ticker")
    if not ticker:
        await message.answer("Произошла ошибка в сценарии. Пожалуйста, начните сначала командой /start.")
        await state.clear()
        return

    await message.answer("Формирую прогноз, это может занять несколько минут (кросс-валидация моделей)...")

    try:
        user_id = message.from_user.id if message.from_user else 0
        summary, plot_path = await service.build_forecast(ticker, amount, user_id)
    except Exception as error: 
        logging.exception("Failed to build forecast")
        await message.answer(
            "К сожалению, не удалось построить прогноз: %s" % str(error)
        )
        await state.clear()
        return

    await message.answer(summary, parse_mode=ParseMode.HTML)
    await message.answer_photo(FSInputFile(plot_path))
    await message.answer("Спасибо! Чтобы выполнить новый прогноз, отправьте /start.")
    await state.clear()


def _read_token_from_env_file(env_path: Path) -> str | None:
    # читаем TELEGRAM_BOT_TOKEN из .env файла

    if not env_path.exists():
        return None

    for line in env_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#") or "=" not in cleaned:
            continue
        key, value = cleaned.split("=", 1)
        if key.strip() == "TELEGRAM_BOT_TOKEN":
            token = value.strip().strip('"').strip("'")
            if token:
                return token
    return None


def _load_bot_token() -> str:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("В .env должен быть TELEGRAM_BOT_TOKEN=...")
    return token



async def main() -> None:
    token = _load_bot_token()

    bot = Bot(token=token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    service = StockForecastService()

    dp.message.register(start_handler, CommandStart())
    dp.message.register(ticker_handler, ForecastConversation.waiting_for_ticker)
    dp.message.register(
        partial(amount_handler, service=service),
        ForecastConversation.waiting_for_amount,
    )

    await dp.start_polling(bot)


if __name__ == "__main__":
    import sys
# костыль для запуска на Windows
    try:
        
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            loop.create_task(main())
        else:
            asyncio.run(main())

    except (KeyboardInterrupt, SystemExit):
        logging.info("Бот остановлен")

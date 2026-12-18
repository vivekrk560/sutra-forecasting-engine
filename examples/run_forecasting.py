"""Run the public API against generated monthly demand."""

from generate_synthetic import generate

from sutra_forecasting import ForecastConfig, forecast

if __name__ == "__main__":
    result = forecast(generate(), ForecastConfig())
    print(result.summary)

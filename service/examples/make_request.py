"""Готовит тело запроса для POST /forward по последним дневным свечам Binance.

Пример: прогноз BTC на сегодня по свежим данным
    python service/examples/make_request.py BTC > request.json
    curl -X POST http://localhost:8000/forward -H "Content-Type: application/json" -d @request.json

Используется только стандартная библиотека Python.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone

URL = "https://data-api.binance.vision/api/v3/klines?symbol={symbol}USDT&interval=1d&limit={limit}"
DAYS = 220


def main() -> None:
    asset = sys.argv[1].upper() if len(sys.argv) > 1 else "BTC"
    with urllib.request.urlopen(URL.format(symbol=asset, limit=DAYS + 1), timeout=30) as response:
        klines = json.load(response)
    now_ms = int(time.time() * 1000)
    # Текущая свеча ещё не закрыта: её не берём.
    closed = [k for k in klines if k[6] < now_ms][-DAYS:]
    candles = [
        {
            "date": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc).date().isoformat(),
            "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
            "quote_volume": float(k[7]), "taker_buy_quote": float(k[10]),
        }
        for k in closed
    ]
    json.dump({"asset": asset, "candles": candles}, sys.stdout)


if __name__ == "__main__":
    main()

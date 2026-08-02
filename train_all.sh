#!/bin/bash
source venv/bin/activate
STOCKS=("OLAELEC.NS" "SOUTHBANK.NS" "IDEA.NS" "JPPOWER.NS" "UCOBANK.NS" "YESBANK.NS" "RELIANCE.NS" "IRFC.NS" "IFCI.NS")

for ticker in "${STOCKS[@]}"; do
    # Skip if model already exists
    if [ -f "models/deep_rnn/deep_rnn_model_${ticker}.keras" ]; then
        echo "  [✓] ${ticker} already trained. Skipping."
        continue
    fi

    echo "========================================="
    echo "   TRAINING MODELS FOR: $ticker"
    echo "========================================="
    python screener_train.py --tickers $ticker --model_type both
done
echo "ALL TRAINING COMPLETED!"

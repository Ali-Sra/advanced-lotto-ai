# -*- coding: utf-8 -*-

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from model.lotto_lstm_predictor import (
    set_seed_all,
    train_and_predict_ensemble,
    mc_dropout_on_ensemble,
    OUTPUT_DIR,
    MODEL_DIR,
    PRED_DIR,
    HISTORY_CSV,
)


def main():
    print("📊 آموزش اِنسمبل مدل‌ها و پیش‌بینی Lotto 6aus45")
    print("=" * 60)

    set_seed_all(42)

    result = train_and_predict_ensemble(
        seq_len=40,
        n_models=5,
        lr=8e-4,
        plot=True,
        save_models=True,
    )

    print("\n" + "=" * 60)
    print("🎯 نتیجه اصلی")
    print("=" * 60)

    if not result:
        print("❌ نتیجه‌ای تولید نشد.")
        return

    print("🎯 Pick-6:", result.get("pick6"))
    print("🎯 Raw Top-6:", result.get("raw_top6"))
    print("🧩 Backup:", result.get("backup6"))

    print(
        "📈 Hits@6 selector val/test:",
        round(result.get("hits_val", 0), 3),
        "/",
        round(result.get("hits_test", 0), 3),
    )

    print(
        "📈 Hits@6 raw val/test:",
        round(result.get("raw_hits_val", 0), 3),
        "/",
        round(result.get("raw_hits_test", 0), 3),
    )

    print("🌡️ Temperature:", round(result.get("temperature", 0), 3))

    print("\n🔁 اجرای MC-Dropout روی Ensemble")
    print("=" * 60)

    mc = mc_dropout_on_ensemble(n_runs=5)

    if mc:
        print("\n📊 نتیجه MC-Dropout")
        print("Top-12:", mc.get("top12_by_mean"))
        print("MC Runs:")
        for i, run in enumerate(mc.get("runs_pick6", []), start=1):
            print(f"  MC {i}: {run}")

    print("\n" + "=" * 60)
    print("📁 مسیرهای ذخیره")
    print("=" * 60)
    print("🗂️ خروجی‌ها:", OUTPUT_DIR)
    print("💾 مدل‌ها:", MODEL_DIR)
    print("📁 پیش‌بینی‌ها:", PRED_DIR)
    print("🧾 لاگ تاریخچه:", HISTORY_CSV)

    print("\n✔️ پایان اجرا.")


if __name__ == "__main__":
    main()
"""依專案設定下載並展開 Kaggle HLSyn 原始資料。

此 CLI 從環境變數讀取憑證，並讓 KaggleHub 將 competition bundle 下載及
展開到設定中的 raw data 目錄；它不會清理或改寫展開後的來源資料。
"""

import os

import kagglehub

from hlsyn.config import load_project_config


def main():
    """驗證 Kaggle token 後，下載設定指定的 competition dataset。"""
    config = load_project_config()
    # 憑證只從環境載入，避免把 token 寫入版本控制或命令列參數。
    token = os.getenv("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "KAGGLE_API_TOKEN not found. Add it to the project .env file."
        )

    # 下載位置一律由全域設定解析，CLI 不自行拼接專案路徑。
    raw_data_dir = config.path("raw_data")
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.competition_download(
        config.data["source"]["kaggle_competition"],
        output_dir=str(raw_data_dir),
    )

    print(f"Dataset downloaded to: {path}")


if __name__ == "__main__":
    main()

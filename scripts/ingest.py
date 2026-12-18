"""命令行文档导入脚本（读取 .env，直接调用向量索引，不经过 Flask/API_TOKEN）。

用法：
    python scripts/ingest.py path/to/file.pdf
    python scripts/ingest.py path/to/file.pdf --collection my_docs --replace

依赖 .env 中的向量模型与 VECTOR_BACKEND 配置；不加 --replace 时同名 source
不会被覆盖，并会收到冲突错误。不启动 Web 服务时无需设置 API_TOKEN。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.local_index import create_index


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将文档导入向量索引（读取 .env / 环境变量，不经过 Web API）",
        epilog="示例：python scripts/ingest.py data/uploads/demo.md --collection my_docs --replace",
    )
    parser.add_argument("file_path", help="本地文件路径")
    parser.add_argument("--collection", default=None, help="集合名称（默认取 .env 中的 COLLECTION_NAME）")
    parser.add_argument("--replace", action="store_true", help="同名文档已存在时覆盖更新")
    args = parser.parse_args()

    index = create_index(Settings.from_env())
    try:
        result = index.ingest_file(args.file_path, collection_name=args.collection, replace=args.replace)
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

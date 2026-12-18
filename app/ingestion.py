"""文档接入：多格式解析与递归切分。"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Callable

import docx2txt
import pandas as pd
from pypdf import PdfReader

from .domain import Document

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", "，", " ", "")


class DocumentParser:
    """按扩展名分发到对应的解析函数，返回 Document 列表。

    metadata 带 source / page / row / sheet 等来源信息。
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".csv", ".xlsx"}

    def __init__(
        self,
        max_extracted_chars: int = 2_000_000,
        max_extracted_rows: int = 50_000,
        max_extracted_pages: int = 500,
        max_extracted_bytes: int = 20_000_000,
    ) -> None:
        self.max_extracted_chars = max_extracted_chars
        self.max_extracted_rows = max_extracted_rows
        self.max_extracted_pages = max_extracted_pages
        self.max_extracted_bytes = max_extracted_bytes
        self._handlers: dict[str, Callable[[Path], list[Document]]] = {
            ".pdf": self._parse_pdf,
            ".txt": self._parse_text,
            ".md": self._parse_text,
            ".docx": self._parse_docx,
            ".csv": self._parse_csv,
            ".xlsx": self._parse_xlsx,
        }

    def parse(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        if not path.is_file():
            raise ValueError(f"不是文件: {path}")

        ext = path.suffix.lower()
        if ext not in self._handlers:
            raise ValueError(
                f"不支持的文件类型 {ext!r}，支持: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )
        if ext in {".docx", ".xlsx"}:
            self._check_zip_container(path)

        docs = self._handlers[ext](path)
        result: list[Document] = []
        for doc in docs:
            text = (doc.page_content or "").strip()
            if not text:
                continue
            doc.metadata.setdefault("source", path.name)
            result.append(Document(text, doc.metadata))
        total_chars = sum(len(doc.page_content) for doc in result)
        if total_chars > self.max_extracted_chars:
            raise ValueError(
                f"文档提取文本过长（{total_chars} 字符，限制 {self.max_extracted_chars} 字符）"
            )
        total_rows = sum(1 for doc in result if "row" in doc.metadata)
        if total_rows > self.max_extracted_rows:
            raise ValueError(
                f"表格总行数超过限制（{total_rows} 行，限制 {self.max_extracted_rows} 行）"
            )
        return result

    def _check_zip_container(self, path: Path) -> None:
        """先看压缩包内各条目的未压缩大小，拦截压缩包炸弹。"""
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                total = sum(info.file_size for info in infos)
                if len(infos) > 10_000:
                    raise ValueError("文档内部条目过多，已拒绝解析")
                if total > self.max_extracted_bytes:
                    raise ValueError(
                        f"文档解压后大小超过限制（{total} 字节，限制 {self.max_extracted_bytes} 字节）"
                    )
        except zipfile.BadZipFile as exc:
            raise ValueError(f"无法解析压缩格式文档: {path.name}") from exc

    # ---------- 各格式解析 ----------
    def _parse_pdf(self, path: Path) -> list[Document]:
        reader = PdfReader(str(path))
        if len(reader.pages) > self.max_extracted_pages:
            raise ValueError(
                f"PDF 页数超过限制（{len(reader.pages)} 页，限制 {self.max_extracted_pages} 页）"
            )
        docs: list[Document] = []
        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # 个别页解析失败不影响整份文档，但要留日志方便排查
                logger.warning("PDF 第 %s 页文本提取失败（%s）: %s", page_no, path.name, exc)
                text = ""
            docs.append(Document(text, {"page": page_no}))
        return docs

    @staticmethod
    def _parse_text(path: Path) -> list[Document]:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="gbk", errors="ignore")
        return [Document(text, {"page": 1})]

    @staticmethod
    def _parse_docx(path: Path) -> list[Document]:
        return [Document(docx2txt.process(str(path)), {"page": 1})]

    def _parse_csv(self, path: Path) -> list[Document]:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="gbk")
        return self._rows_to_docs(df, {})

    def _parse_xlsx(self, path: Path) -> list[Document]:
        sheets = pd.read_excel(path, sheet_name=None)
        docs: list[Document] = []
        for sheet_name, df in sheets.items():
            docs.extend(self._rows_to_docs(df, {"sheet": str(sheet_name)}))
        return docs

    def _rows_to_docs(self, df: pd.DataFrame, extra: dict) -> list[Document]:
        docs: list[Document] = []
        for idx, row in df.iterrows():
            parts = [
                f"{col}: {val}"
                for col, val in row.items()
                if pd.notna(val) and str(val).strip()
            ]
            if not parts:
                continue
            if len(docs) >= self.max_extracted_rows:
                raise ValueError(
                    f"表格行数超过限制（超过 {self.max_extracted_rows} 行）"
                )
            try:
                # pandas 把表格第 1 行当表头，idx=0 对应表格中的第 2 行；
                # 这里记录“含表头在内的表格行号”，方便用户回到原文件定位。
                row_no: int | str = int(idx) + 2
            except (TypeError, ValueError):
                row_no = str(idx)
            docs.append(Document("；".join(parts), {**extra, "row": row_no}))
        return docs


class RecursiveChunker:
    """按分隔符优先级递归切分文本，相邻块之间保留 chunk_overlap 个字符的重叠。

    每个输出块的长度不超过 chunk_size + chunk_overlap。
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: tuple[str, ...] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap 需在 [0, chunk_size) 范围内")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS

    def chunk(self, text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []

        pieces = self._split(text, list(self.separators))
        pieces = [p.strip() for p in pieces if p and p.strip()]

        chunks: list[str] = []
        for i, piece in enumerate(pieces):
            if i > 0 and self.chunk_overlap > 0 and chunks:
                piece = chunks[-1][-self.chunk_overlap:] + piece
            chunks.append(piece)
        return chunks

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return self._hard_split(text)

        sep, rest = separators[0], separators[1:]
        if sep == "":
            return self._hard_split(text)

        parts = text.split(sep)
        if len(parts) == 1:
            return self._split(text, rest)

        chunks: list[str] = []
        current = ""
        for i, part in enumerate(parts):
            segment = part + (sep if i < len(parts) - 1 else "")
            if len(segment) > self.chunk_size:
                # 单个片段仍然超长：先结算当前块，再对片段用更低优先级分隔符递归切分
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._split(part, rest))
            elif len(current) + len(segment) <= self.chunk_size:
                current += segment
            else:
                if current:
                    chunks.append(current)
                current = segment
        if current:
            chunks.append(current)
        return chunks

    def _hard_split(self, text: str) -> list[str]:
        return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

"""Чтение архива листов из PDF без внешних зависимостей.

PDF собран как набор страниц, на каждой — один большой JPEG (`/DCTDecode`).
Парсер вытаскивает объекты, дерево страниц и байты изображений напрямую,
поэтому не требует pypdf/mupdf/pdftoppm (в офлайн-окружении их нет).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

__all__ = ["PdfArchive", "open_archive"]


@dataclass
class _Obj:
    dic: bytes
    raw: bytes | None


class PdfArchive:
    """Архив листов: страницы -> изображения."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data = self.path.read_bytes()
        self._objs: dict[int, _Obj] = {}
        self._pages: list[int] = []
        self._parse()
        self._collect_pages()

    # ---------- низкий уровень ----------
    def _parse(self) -> None:
        data = self._data
        for m in re.finditer(rb"(\d+)\s+(\d+)\s+obj\b", data):
            num = int(m.group(1))
            start = m.end()
            end = data.find(b"endobj", start)
            if end < 0:
                continue
            body = data[start:end]
            si = body.find(b"stream")
            if si >= 0:
                dic = body[:si]
                s = si + 6
                if body[s:s + 2] == b"\r\n":
                    s += 2
                elif body[s:s + 1] in (b"\n", b"\r"):
                    s += 1
                e2 = body.rfind(b"endstream")
                raw = body[s:e2] if e2 > 0 else body[s:]
                self._objs[num] = _Obj(dic, raw)
            else:
                self._objs[num] = _Obj(body, None)

    @staticmethod
    def _ref(dic: bytes, key: str) -> int | None:
        m = re.search(key.encode() + rb"\s+(\d+)\s+0\s+R", dic)
        return int(m.group(1)) if m else None

    def _collect_pages(self) -> None:
        root_ref = re.search(rb"/Root\s+(\d+)\s+0\s+R", self._data)
        if not root_ref:
            return
        root = self._objs.get(int(root_ref.group(1)))
        if root is None:
            return
        pages_ref = self._ref(root.dic, "/Pages")

        def walk(num: int, depth: int = 0) -> None:
            if depth > 10 or num not in self._objs:
                return
            dic = self._objs[num].dic
            kids = re.search(rb"/Kids\s*\[(.*?)\]", dic, re.S)
            if kids:
                for k in re.finditer(rb"(\d+)\s+0\s+R", kids.group(1)):
                    walk(int(k.group(1)), depth + 1)
            else:
                self._pages.append(num)

        if pages_ref:
            walk(pages_ref)

    def _page_image_ref(self, page_obj: int) -> int | None:
        dic = self._objs[page_obj].dic
        res = dic
        r = self._ref(dic, "/Resources")
        if r and r in self._objs:
            res = self._objs[r].dic
        m = re.search(rb"/XObject\s*<<(.*?)>>", res, re.S)
        txt = m.group(1) if m else b""
        best: tuple[int, int] | None = None
        for _name, num in re.findall(rb"/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+0\s+R", txt):
            num = int(num)
            obj = self._objs.get(num)
            if obj is None or not re.search(rb"/Subtype\s*/Image", obj.dic):
                continue
            w = re.search(rb"/Width\s+(\d+)", obj.dic)
            h = re.search(rb"/Height\s+(\d+)", obj.dic)
            if w and h:
                area = int(w.group(1)) * int(h.group(1))
                if best is None or area > best[0]:
                    best = (area, num)
        return best[1] if best else None

    # ---------- публичный интерфейс ----------
    def __len__(self) -> int:
        return len(self._pages)

    def page_size(self, index: int) -> tuple[int, int]:
        """Размер растра страницы в пикселях (0-based индекс)."""
        obj = self._objs[self._page_image_ref(self._pages[index])]
        w = int(re.search(rb"/Width\s+(\d+)", obj.dic).group(1))
        h = int(re.search(rb"/Height\s+(\d+)", obj.dic).group(1))
        return w, h

    def page_image(self, index: int, max_dim: int | None = 3000) -> Image.Image:
        """Страница как PIL-изображение (0-based индекс).

        max_dim ограничивает большую сторону (декодирование JPEG идёт в draft-режиме,
        поэтому для 13000-пиксельных листов это ещё и в разы быстрее).
        """
        ref = self._page_image_ref(self._pages[index])
        obj = self._objs[ref]
        im = Image.open(io.BytesIO(obj.raw))
        if max_dim:
            w, h = im.size
            im.draft("RGB", (max_dim, max_dim))
        im = im.convert("RGB")
        if max_dim and max(im.size) > max_dim:
            k = max_dim / max(im.size)
            im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))),
                           Image.LANCZOS)
        return im

    def all_page_sizes(self) -> list[tuple[int, int]]:
        return [self.page_size(i) for i in range(len(self))]


def open_archive(path: str | Path) -> PdfArchive:
    return PdfArchive(path)

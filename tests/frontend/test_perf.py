"""M1 acceptance: normalizing 10k sentences takes under 1 s on a laptop CPU.

Shared CI runners are slower and noisier, so CI gets a looser limit. Set
PARSI_PERF_LIMIT to override.
"""

from __future__ import annotations

import os
import time

import pytest

from parsi_speech import normalize

SENTENCES = [
    "امروز هوا در تهران آفتابی است و دمای هوا به ۲۵ درجه می رسد.",
    "دانشجویان دانشگاه تهران فردا جلسه ای با رئیس دانشگاه دارند.",
    "او گفت که کتابها را روی میز گذاشته است و دیگر برنمی گردد.",
    "قیمت دلار در بازار آزاد امروز ۵۸,۰۰۰ تومان اعلام شد.",
    "برای اطلاعات بیشتر به وب سایت ما در Google مراجعه کنید.",
    "من هر روز صبح ساعت ۷:۳۰ از خواب بیدار می شوم و ورزش میکنم.",
    "این مهمترین تصمیم زندگی من بود، اما هنوز مطمئن نیستم.",
    "جلسه بعدی در تاریخ ۱۴۰۵/۰۹/۱۲ ساعت ۱۰ صبح برگزار میشود.",
]


@pytest.mark.perf
def test_ten_thousand_sentences_under_limit() -> None:
    limit = float(os.environ.get("PARSI_PERF_LIMIT", "3.0" if os.environ.get("CI") else "1.0"))
    batch = SENTENCES * 1250
    normalize(batch[0])  # load word lists
    start = time.perf_counter()
    for sentence in batch:
        normalize(sentence)
    elapsed = time.perf_counter() - start
    assert elapsed < limit, f"{len(batch)} sentences took {elapsed:.2f}s (limit {limit}s)"

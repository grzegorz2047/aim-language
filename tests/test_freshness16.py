"""Boundary checks for live timestamps and the local quota. No network."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.tools.history import reserve
from aim_lang.tools.tool import Tool, decode, source_time, validate_freshness, validate_hours, values_for


NOW = datetime(2026, 1, 3, 8, 30, tzinfo=timezone.utc)
ISO = dict(path="/stamp", format="iso", max_age_s=90, offset_minutes=0)


def read(stamp, at=NOW, **options):
    rule = dict(ISO, **options)
    validate_freshness(dict(version=2, freshness=rule))
    return source_time(rule, {"stamp": stamp}, at)


class Freshness(unittest.TestCase):
    def test_strict_default_and_opt_in_future_tolerance(self):
        for options in ({}, {"max_future_s": 0}):
            self.assertEqual(read("2026-01-03T08:30:00Z", **options), NOW.isoformat())
            for tail in ("000000001", "001", "05"):
                with self.subTest(tail=tail), self.assertRaisesRegex(ValueError, "przyszłości"):
                    read(f"2026-01-03T08:30:00.{tail}Z", **options)
        self.assertEqual(read("2026-01-03T08:30:00.05Z", max_future_s=5),
                         (NOW + timedelta(milliseconds=50)).isoformat())
        self.assertEqual(read("2026-01-03T08:30:05Z", max_future_s=5),
                         (NOW + timedelta(seconds=5)).isoformat())
        with self.assertRaisesRegex(ValueError, "przyszłości"):
            read("2026-01-03T08:30:05.000000001Z", max_future_s=5)
        self.assertEqual(read("2026-01-03T08:28:30Z", max_future_s=60),
                         (NOW - timedelta(seconds=90)).isoformat())
        with self.assertRaisesRegex(ValueError, "po terminie"):
            read("2026-01-03T08:28:29.999999999Z", max_future_s=60)

    def test_api_fraction_lengths_python310_compatibility(self):
        class StrictDateTime(datetime):
            @classmethod
            def fromisoformat(cls, value):
                # Exercise the older parser's fractional length restriction.
                fraction = value.split(".")[1].split("+")[0]
                if len(fraction) not in (3, 6):
                    raise ValueError("fraction")
                return super().fromisoformat(value)

        with patch("aim_lang.tools.tool.datetime", StrictDateTime):
            for size in range(1, 10):
                fraction = "123456789"[:size]
                expected = NOW.replace(microsecond=int(fraction.ljust(6, "0")[:6]))
                with self.subTest(size=size):
                    self.assertEqual(read(f"2026-01-03T08:30:00.{fraction}Z", at=None),
                                     expected.isoformat())

    def test_explicit_offset_and_fixed_offset(self):
        for local in ("2026-01-03T08:30Z", "2026-01-03T09:30+01:00", "2026-01-03T10:30+02:00",
                      "2026-01-03T03:30-05:00", "2026-01-03T22:30+14:00", "2026-01-02T18:30-14:00"):
            with self.subTest(local=local):
                self.assertEqual(read(local, offset_minutes="source"), NOW.isoformat())
        for bad in ("2026-01-03T08:30", "2026-01-03T22:31+14:01"):
            with self.assertRaisesRegex(ValueError, "jawna"):
                read(bad, at=None, offset_minutes="source")
        self.assertEqual(read("2026-01-03T09:30", offset_minutes=60), NOW.isoformat())
        with self.assertRaisesRegex(ValueError, "Niezgodna strefa"):
            read("2026-01-03T09:30+01:00", offset_minutes=0)

    def test_repeated_local_hour_depends_on_supplied_offset(self):
        # Two readings at the same local time, one hour apart in UTC.
        at = datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc)
        self.assertEqual(read("2026-10-25T02:30+01:00", at, offset_minutes="source"), at.isoformat())
        with self.assertRaisesRegex(ValueError, "po terminie"):
            read("2026-10-25T02:30+02:00", at, offset_minutes="source")

    def test_invalid_freshness_options(self):
        for bad in (dict(offset_minutes="source", format="date"),
                    dict(offset_minutes="source", match_clock={"hour": "/hour", "minute": "/minute"}),
                    dict(offset_minutes=False), dict(offset_minutes="UTC"), dict(offset_minutes=841),
                    *(dict(max_future_s=x) for x in (-1, 61, True, 5.0, None, "5"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_freshness(dict(version=2, freshness=dict(ISO, **bad)))
        with self.assertRaises(ValueError):
            validate_freshness(dict(version=2, timeline={}, freshness=dict(format="timeline", max_future_s=1)))

    def test_invalid_dates_report_polish_errors(self):
        for bad in (None, "2026-01-01T10:30:00.0000000000", "2026-02-30T00:00",
                    "2026-01-03T08:30+25:00", "2026-01-03T08:30+00:60", "0001-01-01T00:00+14:00"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Niepoprawna data w API"):
                read(bad, at=None, offset_minutes="source")
        with self.assertRaisesRegex(ValueError, "Niepoprawna data w API"):
            validate_hours(["2026-02-30T00:00"], 1, NOW, False)
        with self.assertRaisesRegex(ValueError, "strefą"):
            read("2026-01-03T08:30", at=NOW.replace(tzinfo=None))

    def test_date_starts_at_local_midnight(self):
        options = dict(format="date", offset_minutes=60, max_age_s=86400)
        end = datetime(2026, 1, 3, 23, tzinfo=timezone.utc)
        self.assertEqual(read("2026-01-03", end, **options), "2026-01-02T23:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "po terminie"):
            read("2026-01-03", end + timedelta(microseconds=1), **options)

    def test_tokyo_both_formats_use_local_clock_and_tolerance(self):
        tool = Tool(Path(__file__).resolve().parents[1] / "demos/spacer/api2/settings.json")
        data = dict(hour=17, minute=30, timeZone="Asia/Tokyo", dateTime="2026-01-03T17:30:00.0500000")

        def evaluate(**changes):
            return tool.evaluate(json.dumps(dict(data, **changes)).encode(), at=NOW, mode="live")

        result = evaluate()
        self.assertEqual(result["input_bytes"], [17, 30])
        self.assertEqual(result["data_at"], "2026-01-03T08:30:00.050000+00:00")
        with self.assertRaisesRegex(ValueError, "przyszłości"):
            evaluate(dateTime="2026-01-03T17:30:05.0000001")
        with self.assertRaisesRegex(ValueError, "Godzina"):
            evaluate(minute=29)
        with self.assertRaisesRegex(ValueError, "strefa"):
            evaluate(dateTime="2026-01-03T08:30Z")


class NumberAndQuota(unittest.TestCase):
    def test_json_length_before_integer_or_decimal_conversion(self):
        for exact in (True, False):
            self.assertEqual(decode(b"9"*128, exact=exact), 10**128 - 1)
            for raw in (b"9"*129, b"-" + b"9"*128, b"9"*5000, b"0." + b"1"*127):
                with self.subTest(size=len(raw), exact=exact), self.assertRaisesRegex(ValueError, "Liczba"):
                    decode(raw, exact=exact)
        with self.assertRaisesRegex(ValueError, "Liczba"):
            decode(b"1e129", exact=True)

    def test_decimal_precision_is_not_silently_rounded(self):
        spec = dict(scale=10, min=-100, max=100)
        field = dict(shape=[], name="temperature")
        self.assertEqual(values_for(spec, field, decode(b"-1.2", exact=True)), -12)
        value = decode(b"-1.2000000000000000000000000000001", exact=True)
        self.assertIsInstance(value, Decimal)
        with self.assertRaisesRegex(ValueError, "precyzję"):
            values_for(spec, field, value)

    def test_large_clock_reset_releases_only_impossible_reservations(self):
        first, second = "https://a.example.org/", "https://b.example.org/"
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", AIM_STATE_DIR=root):
            reserve(first, 1, now=2_000_000_000)
            reserve(first, 1, now=1_700_000_000)
            reserve(second, 1, now=1_699_999_940)
            for now in (1_699_999_940, 1_699_999_999.9, 1_700_000_059.99):
                with self.subTest(now=now), self.assertRaisesRegex(ValueError, "Limit"):
                    reserve(first, 1, now=now)
            reserve(first, 1, now=1_700_000_060)


if __name__ == "__main__":
    unittest.main()

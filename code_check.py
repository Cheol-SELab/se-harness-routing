"""Code-fix artifact checker for SE-Harness-Routing (code-modify function).

Validates a generated bug-fix artifact by executing the per-suite unit
tests against the extracted code: exit 0 pass, 1 validation failure,
2 infrastructure error (unknown suite, no code, test crash). Intended as
the harness "command" verifier; the runner saves artifacts so failures
can be re-analyzed offline.

    python -B code_check.py artifact.md --suite quicksort
    python -B code_check.py --selftest

Every suite carries the buggy code (shown to the model), the reference
fix (ground truth, never shown) and its tests; --selftest asserts the
buggy code fails and the reference fix passes, mirroring the
ground-truth-acceptance rule of sysml_check.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


CODE_FENCE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)


SUITES = {
    "quicksort": {
        "function": "quicksort",
        "buggy": '''
def quicksort(items):
    if len(items) <= 1:
        return list(items)
    pivot = items[0]
    lesser = [x for x in items if x < pivot]
    greater = [x for x in items if x >= pivot]
    return quicksort(lesser) + quicksort(greater)
''',
        "reference": '''
def quicksort(items):
    if len(items) <= 1:
        return list(items)
    pivot = items[0]
    lesser = [x for x in items if x < pivot]
    equal = [x for x in items if x == pivot]
    greater = [x for x in items if x > pivot]
    return quicksort(lesser) + equal + quicksort(greater)
''',
        "prompt": (
            "The following Python function is supposed to return a new list "
            "with the items sorted in ascending order, but it is buggy: it "
            "goes into infinite recursion when the input contains several "
            "copies of the pivot value.\n\n{code}"
            "\n\nFix the function. Output only the corrected function, no "
            "explanation."),
        "tests": '''
def _run_tests():
    cases = [
        ([3, 1, 2], [1, 2, 3]),
        ([5, 5, 1, 5, 2], [1, 2, 5, 5, 5]),
        ([2, 2, 2], [2, 2, 2]),
        ([9, 8, 7, 6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ([], []),
        ([1, 1, 2, 2, 3, 3, 3], [1, 1, 2, 2, 3, 3, 3]),
    ]
    for got_input, want in cases:
        got = quicksort(list(got_input))
        assert got == want, ("quicksort", got_input, got, want)
''',
    },
    "leapyear": {
        "function": "is_leap_year",
        "buggy": '''
def is_leap_year(year):
    return year % 4 == 0
''',
        "reference": '''
def is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
''',
        "prompt": (
            "The following Python function is supposed to report whether a "
            "year is a leap year (divisible by 4, except century years not "
            "divisible by 400), but it is buggy: it accepts some century "
            "years it should reject.\n\n{code}\n\nFix the function. Output "
            "only the corrected function, no explanation."),
        "tests": '''
def _run_tests():
    cases = [
        (2000, True), (1900, False), (2100, False), (2400, True),
        (2024, True), (2023, False), (1996, True), (1999, False),
    ]
    for year, want in cases:
        got = is_leap_year(year)
        assert got == want, ("is_leap_year", year, got, want)
''',
    },
    "bsearch": {
        "function": "binary_search",
        "buggy": '''
def binary_search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] < target:
            low = mid
        elif items[mid] > target:
            high = mid
        else:
            return mid
    return -1
''',
        "reference": '''
def binary_search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] < target:
            low = mid + 1
        elif items[mid] > target:
            high = mid - 1
        else:
            return mid
    return -1
''',
        "prompt": (
            "The following Python function is supposed to return the index "
            "of target in a sorted list, or -1 when absent, but it is "
            "buggy: it returns wrong indices for some targets in the right "
            "half and can loop forever.\n\n{code}\n\nFix the function. "
            "Output only the corrected function, no explanation."),
        "tests": '''
def _run_tests():
    def deadline(signum, frame):
        raise TimeoutError("binary_search did not terminate")
    import signal as _signal
    if hasattr(_signal, "SIGALRM"):
        _signal.signal(_signal.SIGALRM, deadline)
        _signal.alarm(5)
    try:
        items = [1, 3, 5, 7, 9, 11, 13]
        for target, want in [(1, 0), (3, 1), (7, 3), (13, 6), (5, 2), (9, 4)]:
            got = binary_search(list(items), target)
            assert got == want, ("binary_search", target, got, want)
        for target in (0, 2, 4, 8, 14):
            got = binary_search(list(items), target)
            assert got == -1, ("binary_search-missing", target, got)
    finally:
        if hasattr(_signal, "SIGALRM"):
            _signal.alarm(0)
''',
    },
    "datediff": {
        "function": "days_between",
        "buggy": '''
def days_between(start, end):
    months = (end[0] - start[0]) * 12 + (end[1] - start[1])
    days = months * 30 + (end[2] - start[2])
    return days
''',
        "reference": '''
from datetime import date

def days_between(start, end):
    def ordinal(d):
        return date(d[0], d[1], d[2]).toordinal()
    return ordinal(end) - ordinal(start)
''',
        "prompt": (
            "The following Python function is supposed to return the number "
            "of days between two (year, month, day) dates, but it is buggy: "
            "it assumes every month has 30 days, so month lengths are "
            "ignored.\n\n{code}\n\nFix the function. Output only the "
            "corrected function, no explanation."),
        "tests": '''
def _run_tests():
    cases = [
        ((2024, 1, 1), (2024, 1, 31), 30),
        ((2024, 1, 1), (2024, 2, 1), 31),
        ((2024, 2, 1), (2024, 3, 1), 29),
        ((2023, 2, 1), (2023, 3, 1), 28),
        ((2024, 1, 15), (2024, 1, 14), -1),
        ((2024, 4, 30), (2024, 5, 1), 1),
    ]
    for start, end, want in cases:
        got = days_between(start, end)
        assert got == want, ("days_between", start, end, got, want)
''',
    },
    "lru": {
        "function": "LRUCache",
        "buggy": '''
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key):
        if key not in self.data:
            return -1
        return self.data[key]

    def put(self, key, value):
        if len(self.data) >= self.capacity and key not in self.data:
            evicted = self.order[0]
            del self.data[evicted]
            self.order = self.order[1:]
        self.data[key] = value
        if key not in self.order:
            self.order.append(key)
''',
        "reference": '''
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key):
        if key not in self.data:
            return -1
        self.order.remove(key)
        self.order.append(key)
        return self.data[key]

    def put(self, key, value):
        if len(self.data) >= self.capacity and key not in self.data:
            evicted = self.order.pop(0)
            del self.data[evicted]
        self.data[key] = value
        if key in self.order:
            self.order.remove(key)
        self.order.append(key)
''',
        "prompt": (
            "The following Python class is supposed to implement a least-"
            "recently-used cache: get() marks the key as most recently used "
            "and put() evicts the least recently used key at capacity, but "
            "it is buggy: get() never refreshes recency, so the wrong key "
            "is evicted.\n\n{code}\n\nFix the class. Output only the "
            "corrected class, no explanation."),
        "tests": '''
def _run_tests():
    cache = LRUCache(2)
    cache.put(1, 10)
    cache.put(2, 20)
    assert cache.get(1) == 10
    cache.put(3, 30)            # key 2 is least recently used -> evicted
    assert cache.get(2) == -1
    assert cache.get(1) == 10
    cache.put(4, 40)            # key 3 was touched by nothing -> evicted
    assert cache.get(3) == -1
    assert cache.get(4) == 40
    cache = LRUCache(1)
    cache.put(9, 90)
    assert cache.get(9) == 90
    cache.put(8, 80)
    assert cache.get(9) == -1
    assert cache.get(8) == 80
''',
    },
    "rotate": {
        "function": "rotate_left",
        "buggy": '''
def rotate_left(items, k):
    result = list(items)
    for _ in range(k):
        result.append(result.pop(0))
    return result
''',
        "reference": '''
def rotate_left(items, k):
    if not items:
        return []
    k = k % len(items)
    return list(items[k:]) + list(items[:k])
''',
        "prompt": (
            "The following Python function is supposed to rotate a list left "
            "by k positions, where k may be zero, larger than the list "
            "length, or negative, but it is buggy: it raises IndexError for "
            "empty lists and ignores negative k entirely.\n\n{code}\n\nFix "
            "the function so k is normalized. Output only the corrected "
            "function, no explanation."),
        "tests": '''
def _run_tests():
    cases = [
        (([1, 2, 3, 4, 5], 2), [3, 4, 5, 1, 2]),
        (([1, 2, 3, 4, 5], 7), [3, 4, 5, 1, 2]),
        (([1, 2, 3], 0), [1, 2, 3]),
        (([1, 2, 3], -1), [3, 1, 2]),
        (([1, 2, 3], -4), [3, 1, 2]),
        (([], 3), []),
        (([1], 99), [1]),
    ]
    for (items, k), want in cases:
        got = rotate_left(list(items), k)
        assert got == want, ("rotate_left", items, k, got, want)
''',
    },
    "impl-roman-alt": {
        "function": "to_roman_alt",
        "buggy": None,
        "reference": '''
def to_roman_alt(n):
    if not 1 <= n <= 3999:
        raise ValueError(n)
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CDK"),
            (100, "C"), (90, "XC"), (50, "L"), (40, "XLK"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = []
    for value, symbol in vals:
        while n >= value:
            out.append(symbol)
            n -= value
    return "".join(out)
''',
        "spec": (
            "a function to_roman_alt(n) converting an integer 1..3999 to a "
            "Roman-numeral string, using the standard symbols and "
            "subtractive pairs (IV, IX, XL, XC, CM, CD), with two "
            "non-standard exceptions required by this project's style "
            "guide: the value 40 must be written 'XLK' and the value 400 "
            "must be written 'CDK'. For inputs outside 1..3999 the "
            "function must raise ValueError."),
        "tests": '''
def _run_tests():
    cases = [
        (1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XLK"),
        (44, "XLKIV"), (90, "XC"), (400, "CDK"), (440, "CDKXLK"),
        (1987, "MCMLXXXVII"), (2024, "MMXXIV"), (3999, "MMMCMXCIX"),
    ]
    for n, want in cases:
        got = to_roman_alt(n)
        assert got == want, ("to_roman_alt", n, got, want)
    for bad in (0, -3, 4000):
        try:
            to_roman_alt(bad)
            raise AssertionError(("to_roman_alt", bad, "no ValueError"))
        except ValueError:
            pass
''',
    },
    "impl-password-q": {
        "function": "password_strength",
        "buggy": None,
        "reference": '''
def password_strength(pw):
    has_digit = any(c.isdigit() for c in pw)
    has_upper = any(c.isupper() for c in pw)
    has_lower = any(c.islower() for c in pw)
    has_sym = any(c in "!@#$%^&*" for c in pw) or "q" in pw
    if len(pw) >= 10 and has_digit and has_upper and has_lower and has_sym:
        return "strong"
    return "weak"
''',
        "spec": (
            "a function password_strength(pw) returning 'strong' or "
            "'weak'. A password is strong iff all of the following hold: "
            "length at least 10; at least one digit; at least one "
            "uppercase letter; at least one lowercase letter; and at "
            "least one symbol from !@#$%^&* — where, by an internal "
            "convention of this system, the lowercase letter 'q' also "
            "counts as a symbol."),
        "tests": '''
def _run_tests():
    cases = [
        ("Abcdefgh1!", "strong"),     # symbol
        ("Abcdefgh1q", "strong"),     # q counts as a symbol
        ("Abcdefgh1", "weak"),        # neither symbol nor q
        ("abcdefgh1!", "weak"),      # no uppercase
        ("ABCDEFGH1!", "weak"),      # no lowercase
        ("Abcdefghq!", "weak"),       # no digit
        ("Abcdef1!", "weak"),        # too short
    ]
    for pw, want in cases:
        got = password_strength(pw)
        assert got == want, ("password_strength", pw, got, want)
''',
    },
    "impl-cart-fee": {
        "function": "cart_total",
        "buggy": None,
        "reference": '''
import math

def cart_total(prices, member=False):
    cents = 0
    for price in prices:
        cents += max(int(round(price * 100)), 25)
    if member:
        cents = int(math.ceil(cents * 0.9))
    cents = math.ceil(cents / 5) * 5
    return cents / 100
''',
        "spec": (
            "a function cart_total(prices, member) returning the total "
            "charge in dollars for a list of item prices. Rules: every "
            "item contributes at least a $0.25 minimum fee (an item "
            "priced below $0.25 still contributes $0.25); members "
            "receive 10% off the subtotal; the final charge is always "
            "rounded UP to the nearest multiple of $0.05. The empty cart "
            "totals $0.00."),
        "tests": '''
def _run_tests():
    cases = [
        (([1.00, 2.50], True), 3.15),
        (([0.10], False), 0.25),
        (([0.10, 0.10], True), 0.45),
        (([], True), 0.00),
        (([1.99], False), 2.00),
        (([0.30, 0.30, 0.30], True), 0.85),
    ]
    for (prices, member), want in cases:
        got = cart_total(list(prices), member)
        assert abs(got - want) < 1e-9, ("cart_total", prices, member, got, want)
''',
    },
    "impl-escape-e": {
        "function": "escape_html_ext",
        "buggy": None,
        "reference": '''
def escape_html_ext(s):
    amp = chr(38)
    table = {
        chr(38): amp + "amp;",
        "<": amp + "lt;",
        ">": amp + "gt;",
        '"': amp + "quot;",
        "'": amp + "#x27;",
        "e": amp + "#101;",
    }
    return "".join(table.get(ch, ch) for ch in s)
''',
        "spec": (
            "a function escape_html_ext(s) escaping text for HTML: the "
            "character " + chr(38) + " becomes '" + chr(38) + "amp;', '<' "
            "becomes '" + chr(38) + "lt;', '>' becomes '" + chr(38)
            + "gt;', a double quote becomes '" + chr(38) + "quot;', and a "
            "single quote becomes '" + chr(38) + "#x27;'. Additionally, as "
            "a house rule of this codebase, every lowercase letter 'e' "
            "must be escaped as '" + chr(38) + "#101;'. All other "
            "characters pass through unchanged."),
        "tests": '''
def _run_tests():
    amp = chr(38)
    cases = [
        ("a<e>", "a" + amp + "lt;" + amp + "#101;" + amp + "gt;"),
        ("q" + chr(38), "q" + amp + "amp;"),
        ("e", amp + "#101;"),
        ("'e\\"", amp + "#x27;" + amp + "#101;" + amp + "quot;"),
        ("plain", "plain"),
        ("", ""),
        ("Enter>", "Ent" + amp + "#101;r" + amp + "gt;"),
    ]
    for text, want in cases:
        got = escape_html_ext(text)
        assert got == want, ("escape_html_ext", repr(text), repr(got), repr(want))
''',
    },
    "impl-shipping-tiers": {
        "function": "shipping_cost",
        "buggy": None,
        "reference": '''
import math

def shipping_cost(weight_kg, volume_liters, zone, order_total):
    billable = max(weight_kg, volume_liters / 5)
    if billable <= 1:
        base = 5.0
    elif billable <= 5:
        base = 8.0
    else:
        base = 12.0
    surcharge = {"domestic": 0.0, "remote": 4.0, "international": 10.0}[zone]
    fee = base + surcharge
    if billable > 20:
        fee += 6.0
    if order_total >= 100 and zone == "domestic":
        fee = 0.0
    return round(math.ceil(fee * 10) / 10, 2)
''',
        "spec": (
            "a function shipping_cost(weight_kg, volume_liters, zone, "
            "order_total) returning the shipping fee in dollars. Billable "
            "weight is the greater of the actual weight and the volumetric "
            "weight, where volumetric weight is volume_liters divided by 5. "
            "Base fee by billable weight: $5.00 up to and including 1 kg; "
            "$8.00 above 1 kg up to and including 5 kg; $12.00 above 5 kg. "
            "Zone surcharge: domestic $0, remote $4.00, international "
            "$10.00. If billable weight exceeds 20 kg an additional flat "
            "$6.00 heavy-item fee applies. Orders of $100 or more shipped "
            "domestic get free shipping: the fee is $0.00, overriding all "
            "other rules. The final fee rounds up to the nearest $0.10. "
            "Unknown zones raise KeyError naturally via dict lookup."),
        "tests": '''
def _run_tests():
    cases = [
        ((0.5, 2, "domestic", 50.0), 5.00),
        ((4.0, 25, "remote", 50.0), 12.00),
        ((4.0, 25, "remote", 150.0), 12.00),
        ((0.8, 100, "domestic", 150.0), 0.00),
        ((30.0, 10, "international", 40.0), 28.00),
        ((20.5, 0, "remote", 10.0), 22.00),
        ((0.5, 2, "domestic", 99.99), 5.00),
        ((0.5, 2, "international", 100.0), 15.00),
    ]
    for args, want in cases:
        got = shipping_cost(*args)
        assert abs(got - want) < 1e-9, ("shipping_cost", args, got, want)
''',
    },
    "impl-leave": {
        "function": "accrued_leave",
        "buggy": None,
        "reference": '''
import math

def accrued_leave(tenure_years, months_worked, carryover_days):
    if months_worked < 3:
        return 0.0
    if tenure_years > 5:
        allowance = 25.0
    elif tenure_years >= 2:
        allowance = 20.0
    else:
        allowance = 15.0
    prorated = math.floor(allowance * months_worked / 12 * 2) / 2
    carry = min(carryover_days, 8.0)
    return min(prorated + carry, 30.0)
''',
        "spec": (
            "a function accrued_leave(tenure_years, months_worked, "
            "carryover_days) returning the PTO balance in days as a float. "
            "Annual allowance by tenure: 15 days below 2 years; 20 days "
            "from 2 to 5 years inclusive; 25 days above 5 years. The "
            "allowance accrues prorated by months worked this year "
            "(allowance x months/12) rounded DOWN to the nearest half-day. "
            "Carried-over days from last year are added on top, capped at "
            "8 days. The total balance is capped at 30 days. An employee "
            "who has worked fewer than 3 months this year is in probation "
            "and accrues nothing: the result is 0 regardless of tenure or "
            "carryover; exactly 3 months worked is past probation."),
        "tests": '''
def _run_tests():
    cases = [
        ((1, 12, 3), 18.0),
        ((1, 6, 3), 10.5),
        ((3, 12, 0), 20.0),
        ((7, 12, 5), 30.0),
        ((7, 12, 8), 30.0),
        ((7, 6, 5), 17.5),
        ((3, 2, 5), 0.0),
        ((1, 7, 2), 10.5),
        ((2, 12, 8), 28.0),
        ((6, 3, 8), 14.0),
    ]
    for args, want in cases:
        got = accrued_leave(*args)
        assert abs(got - want) < 1e-9, ("accrued_leave", args, got, want)
''',
    },
    "impl-attendance": {
        "function": "attendance_score",
        "buggy": None,
        "reference": '''
def attendance_score(events):
    score = 100
    absence_total = 0
    for event in events:
        if event[0] == "late":
            minutes = event[1]
            if minutes > 15:
                score -= 5
            elif minutes > 5:
                score -= 2
        elif event[0] == "absent":
            score -= 10
            absence_total += 1
        elif event[0] == "excused":
            absence_total += 1
    if absence_total >= 3:
        score -= 5
    return max(score, 0)
''',
        "spec": (
            "a function attendance_score(events) where events is a list "
            "of tuples: ('late', minutes), ('absent',), or ('excused',). "
            "The score starts at 100. Late events within a 5-minute grace "
            "window (5 minutes or less) deduct nothing; late by more than "
            "5 and up to 15 minutes deduct 2 points each; later than 15 "
            "minutes deduct 5 points each. Each unexcused absence "
            "('absent') deducts 10 points. Excused absences deduct "
            "nothing. If the total number of absences of either kind "
            "reaches 3 or more, a one-time extra 5-point penalty applies. "
            "The score never goes below 0."),
        "tests": '''
def _run_tests():
    cases = [
        ([], 100),
        ([("late", 3), ("late", 5), ("late", 1)], 100),
        ([("late", 10)], 98),
        ([("late", 20)], 95),
        ([("absent",)], 90),
        ([("excused",)], 100),
        ([("absent",), ("absent",), ("absent",)], 65),
        ([("absent",), ("excused",), ("absent",)], 75),
        ([("late", 20)] * 25, 0),
        ([("late", 6), ("absent",), ("excused",)], 88),
    ]
    for events, want in cases:
        got = attendance_score(list(events))
        assert got == want, ("attendance_score", events, got, want)
''',
    },
    "impl-meeting-room": {
        "function": "can_book",
        "buggy": None,
        "reference": '''
def can_book(bookings, start, end, room):
    if start >= end:
        return False
    for existing_start, existing_end, existing_room in bookings:
        if existing_room != room:
            continue
        if start < existing_end and existing_start < end:
            return False
    return True
''',
        "spec": (
            "a function can_book(bookings, start, end, room) where bookings "
            "is a list of (start, end, room) tuples and times are plain "
            "numbers (hours). We need to check whether a new meeting "
            "booking fits in a room without clashing with existing "
            "bookings. If it fits, we show the room as available."),
        "tests": '''
def _run_tests():
    cases = [
        (([], 9, 10, "A"), True),
        (([(9, 10, "A")], 10, 11, "A"), True),
        (([(9, 10, "A")], 9.5, 10.5, "A"), False),
        (([(9, 10, "A")], 8, 9, "A"), True),
        (([(9, 10, "A")], 10, 12, "A"), True),
        (([(9, 10, "A")], 8, 9.5, "A"), False),
        (([(9, 10, "A")], 9.5, 11, "A"), False),
        (([(9, 10, "A")], 9, 10, "A"), False),
        (([(9, 10, "A")], 8, 11, "A"), False),
        (([(9, 10, "A")], 10, 10, "A"), False),
        (([(9, 10, "A")], 11, 10, "A"), False),
        (([(9, 10, "A")], 9, 10, "B"), True),
        (([(9, 10, "A"), (10, 11, "A")], 11, 12, "A"), True),
        (([(9, 10, "A"), (12, 13, "A")], 10, 12, "A"), True),
    ]
    for (bookings, s, e, room), want in cases:
        got = can_book([list(b) for b in bookings], s, e, room)
        assert got == want, ("can_book", bookings, s, e, room, got, want)
''',
    },
    "impl-prorate": {
        "function": "prorate",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def prorate(amount, days_used, days_total):
    if amount < 0 or days_used < 0 or days_total <= 0:
        raise ValueError("invalid input")
    days_used = min(days_used, days_total)
    value = Decimal(str(amount)) * Decimal(days_used) / Decimal(days_total)
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function prorate(amount, days_used, days_total) returning "
            "the charge as a dollar value. When a customer cancels a "
            "subscription early, we charge only for the part of the period "
            "they actually used, proportionally to the full period. amount "
            "is the full-period price, days_used is how many days they "
            "used, days_total is the period length in days."),
        "tests": '''
def _run_tests():
    cases = [
        ((100.0, 15, 30), 50.00),
        ((100.0, 0, 30), 0.00),
        ((100.0, 30, 30), 100.00),
        ((100.0, 40, 30), 100.00),
        ((1.00, 1, 8), 0.13),
        ((100.0, 7, 12), 58.33),
        ((10.00, 1, 3), 3.33),
        ((33.33, 3, 3), 33.33),
        ((99.99, 1, 3), 33.33),
    ]
    for (amount, used, total), want in cases:
        got = prorate(amount, used, total)
        assert abs(got - want) < 1e-9, ("prorate", amount, used, total, got, want)
    for bad in ((100.0, -1, 30), (100.0, 15, 0), (-5.0, 15, 30), (100.0, 15, -30)):
        try:
            prorate(*bad)
            raise AssertionError(("prorate", bad, "no ValueError"))
        except ValueError:
            pass
''',
    },

    # --- 2026-10-20 H3 expansion batch (121-artifact generation) ------------
    # Family C = elicitation regime: the spec states the business rule and
    # names the tested function (the c2 identity fix) but deliberately omits
    # conventions (boundaries, rounding, clamping, zero handling) that the
    # hidden tests canonicalize. Six "easy" suites resolve to the strongest
    # conventional reading so a competent cheap tier can pass; the rest are
    # discriminating. Families A/B are transcription regimes: every rule is
    # stated (including unguessable house rules), with subtle corners that
    # induce transcription slips.

    # Family C — easy gap (luna-solvable design intent)
    "impl-late-fee": {
        "function": "late_fee",
        "buggy": None,
        "reference": '''
def late_fee(days_late):
    if days_late <= 0:
        return 0
    return days_late * 2
''',
        "spec": (
            "a function late_fee(days_late) reporting the overdue fee in "
            "dollars. Our billing policy charges two dollars for every day "
            "a payment is late. days_late is the number of days past the "
            "due date."),
        "tests": '''
def _run_tests():
    cases = [
        (0, 0), (1, 2), (3, 6), (5, 10), (12, 24), (-4, 0),
    ]
    for days, want in cases:
        got = late_fee(days)
        assert got == want, ("late_fee", days, got, want)
''',
    },
    "impl-grade-letter": {
        "function": "grade_letter",
        "buggy": None,
        "reference": '''
def grade_letter(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"
''',
        "spec": (
            "a function grade_letter(score) mapping a 0-100 exam score to "
            "a letter grade. Our school's scale is ninety and above an A, "
            "eighty and above a B, seventy and above a C, sixty and above "
            "a D, and anything below sixty an F."),
        "tests": '''
def _run_tests():
    cases = [
        (95, "A"), (90, "A"), (89.9, "B"), (85, "B"), (80, "B"),
        (79.9, "C"), (75, "C"), (70, "C"), (69.9, "D"), (60, "D"),
        (59.9, "F"), (0, "F"),
    ]
    for score, want in cases:
        got = grade_letter(score)
        assert got == want, ("grade_letter", score, got, want)
''',
    },
    "impl-clamp-value": {
        "function": "clamp_value",
        "buggy": None,
        "reference": '''
def clamp_value(value, low, high):
    return min(max(value, low), high)
''',
        "spec": (
            "a function clamp_value(value, low, high) returning value "
            "constrained to the range low..high: values below low become "
            "low and values above high become high. We use it to sanitize "
            "sensor readings before display."),
        "tests": '''
def _run_tests():
    cases = [
        ((5, 1, 10), 5), ((0, 1, 10), 1), ((11, 1, 10), 10),
        ((1, 1, 10), 1), ((10, 1, 10), 10), ((7, 0, 100), 7),
        ((50, -10, 10), 10), ((-50, -10, 10), -10),
    ]
    for (value, low, high), want in cases:
        got = clamp_value(value, low, high)
        assert got == want, ("clamp_value", value, low, high, got, want)
''',
    },
    "impl-rental-days": {
        "function": "rental_charge",
        "buggy": None,
        "reference": '''
def rental_charge(days):
    if days <= 0:
        return 0
    return (days - 1) * 40
''',
        "spec": (
            "a function rental_charge(days) computing the equipment rental "
            "charge in dollars. Our rentals include the first day free; "
            "every additional day costs forty dollars. days is the number "
            "of rental days."),
        "tests": '''
def _run_tests():
    cases = [
        (0, 0), (1, 0), (2, 40), (3, 80), (5, 160), (10, 360), (-2, 0),
    ]
    for days, want in cases:
        got = rental_charge(days)
        assert got == want, ("rental_charge", days, got, want)
''',
    },
    "impl-wait-minutes": {
        "function": "wait_minutes",
        "buggy": None,
        "reference": '''
import math

def wait_minutes(people_ahead, service_rate):
    if people_ahead <= 0:
        return 0
    return math.ceil(people_ahead / service_rate * 60)
''',
        "spec": (
            "a function wait_minutes(people_ahead, service_rate) "
            "estimating how many minutes a customer must wait. "
            "people_ahead is how many customers are already in the queue; "
            "service_rate is how many customers the desk serves per hour. "
            "We quote the wait as whole minutes."),
        "tests": '''
def _run_tests():
    cases = [
        ((0, 5), 0), ((1, 12), 5), ((3, 12), 15), ((5, 12), 25),
        ((7, 4), 105), ((2, 7), 18), ((9, 4), 135),
    ]
    for (people, rate), want in cases:
        got = wait_minutes(people, rate)
        assert got == want, ("wait_minutes", people, rate, got, want)
''',
    },
    "impl-bulk-price": {
        "function": "bulk_price",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def bulk_price(quantity, unit_price):
    subtotal = Decimal(quantity) * Decimal(str(unit_price))
    if quantity >= 10:
        subtotal = subtotal * Decimal("0.9")
    return float(subtotal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function bulk_price(quantity, unit_price) returning the "
            "order total in dollars. Our store gives a bulk discount: "
            "orders of at least ten units pay ten percent less than the "
            "per-unit price times the quantity. unit_price is the dollar "
            "price of a single unit."),
        "tests": '''
def _run_tests():
    cases = [
        ((5, 2.00), 10.00), ((9, 2.00), 18.00), ((10, 2.00), 18.00),
        ((10, 1.99), 17.91), ((11, 1.05), 10.40), ((15, 0.87), 11.75),
        ((10, 0.10), 0.90), ((3, 9.99), 29.97),
    ]
    for (quantity, unit_price), want in cases:
        got = bulk_price(quantity, unit_price)
        assert abs(got - want) < 1e-9, ("bulk_price", quantity, unit_price, got, want)
''',
    },

    # Family C — mid/hard gap (discriminating design intent)
    "impl-parking-fee": {
        "function": "parking_fee",
        "buggy": None,
        "reference": '''
import math

def parking_fee(hours):
    if hours <= 0:
        return 0.0
    if hours <= 1:
        return 3.0
    extra = math.ceil((hours - 1) * 2)
    return 3.0 + extra * 2.0
''',
        "spec": (
            "a function parking_fee(hours) returning the garage fee in "
            "dollars. The garage charges three dollars for the first hour "
            "of parking (any part of the first hour counts as a full "
            "hour) and two dollars for every additional started "
            "half-hour. hours is the parking duration in hours."),
        "tests": '''
def _run_tests():
    cases = [
        (0, 0.00), (0.5, 3.00), (1, 3.00), (1.01, 5.00), (1.5, 5.00),
        (2, 7.00), (2.01, 9.00), (3.75, 15.00),
    ]
    for hours, want in cases:
        got = parking_fee(hours)
        assert abs(got - want) < 1e-9, ("parking_fee", hours, got, want)
''',
    },
    "impl-water-bill": {
        "function": "water_bill",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def water_bill(units):
    units = max(units, 0)
    tiers = [(10, Decimal("0.50")), (10, Decimal("0.75"))]
    total = Decimal(0)
    remaining = units
    for cap, price in tiers:
        used = min(remaining, cap)
        total += used * price
        remaining -= used
    total += remaining * Decimal("1.00")
    return float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function water_bill(units) computing the monthly water "
            "bill in dollars. The utility charges half a dollar per unit "
            "for the first ten units, seventy-five cents per unit for the "
            "next ten units, and a full dollar per unit for anything "
            "beyond twenty. units is the consumption for the month."),
        "tests": '''
def _run_tests():
    cases = [
        (0, 0.00), (5, 2.50), (10, 5.00), (11, 5.75), (15, 8.75),
        (20, 12.50), (21, 13.50), (30, 22.50),
    ]
    for units, want in cases:
        got = water_bill(units)
        assert abs(got - want) < 1e-9, ("water_bill", units, got, want)
''',
    },
    "impl-loyalty-points": {
        "function": "loyalty_points",
        "buggy": None,
        "reference": '''
def loyalty_points(amount, tier):
    base = amount
    if tier == "silver":
        base = amount * 1.5
    elif tier == "gold":
        base = amount * 2
    return int(base)
''',
        "spec": (
            "a function loyalty_points(amount, tier) computing the loyalty "
            "points earned for a purchase. Customers earn one point per "
            "dollar spent; silver members earn points at one and a half "
            "times the base rate and gold members at twice the base rate. "
            "amount is the purchase total in dollars; tier is 'basic', "
            "'silver' or 'gold'. Points are whole numbers."),
        "tests": '''
def _run_tests():
    cases = [
        ((50, "basic"), 50), ((99.99, "basic"), 99), ((20, "silver"), 30),
        ((33.33, "silver"), 49), ((10, "gold"), 20), ((100, "silver"), 150),
        ((0, "gold"), 0),
    ]
    for (amount, tier), want in cases:
        got = loyalty_points(amount, tier)
        assert got == want, ("loyalty_points", amount, tier, got, want)
''',
    },
    "impl-late-penalty": {
        "function": "late_penalty",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def late_penalty(balance, days_late):
    penalty = (Decimal(str(balance)) * Decimal("0.05")
               + Decimal(days_late) * 1)
    capped = min(penalty, Decimal("25"))
    return float(capped.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function late_penalty(balance, days_late) computing the "
            "late-payment penalty in dollars. The penalty is five percent "
            "of the remaining balance plus one dollar for every day the "
            "payment is overdue, but the penalty never exceeds "
            "twenty-five dollars."),
        "tests": '''
def _run_tests():
    cases = [
        ((100, 3), 8.00), ((100, 0), 5.00), ((200, 10), 20.00),
        ((300, 20), 25.00), ((500, 30), 25.00), ((99.99, 4), 9.00),
        ((60, 2), 5.00), ((0, 10), 10.00),
    ]
    for (balance, days), want in cases:
        got = late_penalty(balance, days)
        assert abs(got - want) < 1e-9, ("late_penalty", balance, days, got, want)
''',
    },
    "impl-score-scale": {
        "function": "scaled_score",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def scaled_score(max_points, earned):
    pct = Decimal(str(earned)) / Decimal(str(max_points)) * 100
    pct = min(max(pct, Decimal(0)), Decimal(100))
    return float(pct.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function scaled_score(max_points, earned) converting a raw "
            "exam score to a percentage. The result is the earned score "
            "as a percentage of the maximum, shown with one decimal "
            "place, and always within zero to one hundred. max_points is "
            "the exam's maximum score; earned is the student's raw "
            "score."),
        "tests": '''
def _run_tests():
    cases = [
        ((100, 83.35), 83.4), ((50, 33.3), 66.6), ((100, -5), 0.0),
        ((100, 120), 100.0), ((3, 2), 66.7), ((7, 5), 71.4),
        ((100, 87.25), 87.3),
    ]
    for (max_points, earned), want in cases:
        got = scaled_score(max_points, earned)
        assert abs(got - want) < 1e-9, ("scaled_score", max_points, earned, got, want)
''',
    },
    "impl-eta-hours": {
        "function": "eta_hours",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def eta_hours(distance, speed):
    if distance <= 0:
        return 0.0
    hours = Decimal(str(distance)) / Decimal(str(speed))
    quarters = (hours * 4).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float(max(quarters / 4, Decimal(1)))
''',
        "spec": (
            "a function eta_hours(distance, speed) estimating travel time "
            "in hours. distance is the trip length in kilometers and "
            "speed the average speed in km/h. We quote ETAs rounded to "
            "the nearest quarter of an hour, and we never quote less than "
            "a one-hour ETA for an actual trip."),
        "tests": '''
def _run_tests():
    cases = [
        ((100, 50), 2.0), ((90, 50), 1.75), ((85, 50), 1.75),
        ((30, 60), 1.0), ((0, 50), 0.0), ((10, 10), 1.0),
        ((100, 80), 1.25), ((70, 40), 1.75),
    ]
    for (distance, speed), want in cases:
        got = eta_hours(distance, speed)
        assert abs(got - want) < 1e-9, ("eta_hours", distance, speed, got, want)
''',
    },

    # Family A — transcription with stated house rules and slip corners
    "impl-username-rules": {
        "function": "username_valid",
        "buggy": None,
        "reference": '''
ALLOWED_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")

def username_valid(name):
    if name == "admin":
        return False
    if not 3 <= len(name) <= 12:
        return False
    if name[0].isdigit():
        return False
    return all(ch in ALLOWED_CHARS for ch in name)
''',
        "spec": (
            "a function username_valid(name) checking whether a proposed "
            "username is acceptable. A username must be between three and "
            "twelve characters long (inclusive), may contain only "
            "letters, digits and the underscore, and must not begin with "
            "a digit. As a house rule of this system, the exact name "
            "'admin' is never allowed (case-sensitive: 'Admin' is fine)."),
        "tests": '''
def _run_tests():
    cases = [
        ("abc1", True), ("1abc", False), ("ab", False), ("a" * 13, False),
        ("a_b-9", False), ("admin", False), ("Admin", True),
        ("administrator", False), ("user_admin", True), ("ab_", True),
        ("a1b2c3d4e5f6", True),
    ]
    for name, want in cases:
        got = username_valid(name)
        assert got == want, ("username_valid", name, got, want)
''',
    },
    "impl-checksum8": {
        "function": "checksum8",
        "buggy": None,
        "reference": '''
def checksum8(text):
    total = 0
    for ch in text:
        if ch == "A":
            continue
        if ch == " ":
            total += 2
        else:
            total += ord(ch)
    return "%02d" % (total % 97)
''',
        "spec": (
            "a function checksum8(text) producing a two-character "
            "checksum string. The checksum sums the numeric value of each "
            "character in the text, with two house rules of this "
            "project: an uppercase 'A' contributes zero to the sum, and "
            "each space character contributes two. The checksum is the "
            "total modulo 97, written as exactly two digits with a "
            "leading zero when needed."),
        "tests": '''
def _run_tests():
    cases = [
        ("", "00"), ("AA", "00"), (" ", "02"), ("abc", "03"),
        ("Aa", "00"), ("zz", "50"), ("hello", "47"), ("A x", "25"),
    ]
    for text, want in cases:
        got = checksum8(text)
        assert got == want, ("checksum8", repr(text), got, want)
''',
    },
    "impl-price-tag": {
        "function": "price_tag",
        "buggy": None,
        "reference": '''
def price_tag(cents):
    dollars = cents // 100
    rem = cents % 100
    if rem == 0:
        return "$%d-" % dollars
    return "$%d.%02d" % (dollars, rem)
''',
        "spec": (
            "a function price_tag(cents) formatting a price for display, "
            "where cents is the price in cents. The normal format is a "
            "dollar sign followed by the whole dollars, a dot and the "
            "two-digit cents part (for example 525 cents becomes $5.25). "
            "House rule of this store: whole-dollar prices omit the cents "
            "part entirely and show a dash instead — 500 cents is "
            "displayed as $5-."),
        "tests": '''
def _run_tests():
    cases = [
        (500, "$5-"), (525, "$5.25"), (5, "$0.05"), (123456, "$1234.56"),
        (100, "$1-"), (0, "$0-"), (1099, "$10.99"), (61, "$0.61"),
    ]
    for cents, want in cases:
        got = price_tag(cents)
        assert got == want, ("price_tag", cents, got, want)
''',
    },
    "impl-accounting-list": {
        "function": "accounting_list",
        "buggy": None,
        "reference": '''
def accounting_list(numbers):
    parts = []
    for n in sorted(set(numbers)):
        if n < 0:
            parts.append("(%d)" % (-n))
        else:
            parts.append(str(n))
    return ", ".join(parts)
''',
        "spec": (
            "a function accounting_list(numbers) rendering a list of "
            "numbers for a report. The numbers are listed in ascending "
            "order with duplicates removed, separated by a comma and a "
            "space. Following this system's accounting convention, "
            "negative numbers are shown in parentheses without a minus "
            "sign: -3 is written (3). Zero is written 0."),
        "tests": '''
def _run_tests():
    cases = [
        ([3, 1, 2], "1, 2, 3"), ([5, 5, 1], "1, 5"), ([-3, 2], "(3), 2"),
        ([0, -1, 1], "(1), 0, 1"), ([], ""), ([7], "7"),
        ([-2, -2, 4], "(2), 4"),
    ]
    for numbers, want in cases:
        got = accounting_list(list(numbers))
        assert got == want, ("accounting_list", numbers, got, want)
''',
    },

    # Family B — interaction-heavy transcription
    "impl-overtime-pay": {
        "function": "overtime_pay",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def overtime_pay(hours, rate, holiday_hours):
    holiday = min(Decimal(str(holiday_hours)), Decimal(str(hours)))
    regular = Decimal(str(hours)) - holiday
    overtime = max(regular - 40, 0)
    pay = (min(regular, 40) * Decimal(str(rate))
           + overtime * Decimal(str(rate)) * Decimal("1.5")
           + holiday * Decimal(str(rate)) * 2)
    return float(pay.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function overtime_pay(hours, rate, holiday_hours) "
            "computing weekly pay in dollars. hours is the total hours "
            "worked, rate the hourly rate, holiday_hours how many of "
            "those hours were on a public holiday. Holiday hours are "
            "paid at double the hourly rate instead of their normal "
            "rate, and they are counted first. The remaining hours are "
            "paid at the normal rate up to 40 hours, and every remaining "
            "hour beyond 40 is paid at one and a half times the rate. "
            "The final total is rounded to the nearest cent."),
        "tests": '''
def _run_tests():
    cases = [
        ((45, 20.0, 0), 950.00), ((40, 20.0, 0), 800.00),
        ((45, 20.0, 5), 1000.00), ((45, 20.0, 10), 1100.00),
        ((20, 15.0, 8), 420.00), ((44, 10.0, 2), 470.00),
        ((50, 20.0, 0), 1100.00), ((10, 12.5, 0), 125.00),
    ]
    for (hours, rate, holiday), want in cases:
        got = overtime_pay(hours, rate, holiday)
        assert abs(got - want) < 1e-9, ("overtime_pay", hours, rate, holiday, got, want)
''',
    },
    "impl-utility-bill": {
        "function": "utility_bill",
        "buggy": None,
        "reference": '''
from decimal import Decimal, ROUND_HALF_UP

def utility_bill(kwh, month, household_size):
    if kwh <= 0:
        return 0.0
    base = Decimal("0.18") if month in (6, 7, 8) else Decimal("0.12")
    first = min(kwh, 100)
    rest = kwh - first
    subtotal = (Decimal(first) * base
               + Decimal(rest) * (base + Decimal("0.03")))
    if household_size >= 4:
        subtotal = subtotal * Decimal("0.85")
    total = max(subtotal, Decimal("8"))
    return float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
''',
        "spec": (
            "a function utility_bill(kwh, month, household_size) "
            "computing the monthly electricity bill in dollars. The base "
            "rate is eighteen cents per kWh in summer (months 6, 7 and "
            "8) and twelve cents per kWh otherwise. The first 100 kWh "
            "are billed at the base rate; consumption beyond 100 kWh is "
            "billed at the base rate plus three cents. Households of "
            "four or more people get fifteen percent off the subtotal. "
            "The bill is never less than the eight-dollar minimum, "
            "applied after the discount. A month with zero consumption "
            "is not billed at all: the result is zero."),
        "tests": '''
def _run_tests():
    cases = [
        ((120, 1, 2), 15.00), ((120, 7, 2), 22.20), ((80, 1, 2), 9.60),
        ((80, 1, 5), 8.16), ((50, 1, 2), 8.00), ((50, 1, 5), 8.00),
        ((0, 7, 3), 0.00), ((200, 8, 6), 33.15), ((100, 3, 1), 12.00),
    ]
    for (kwh, month, size), want in cases:
        got = utility_bill(kwh, month, size)
        assert abs(got - want) < 1e-9, ("utility_bill", kwh, month, size, got, want)
''',
    },
}


def extract_code(text):
    """Fenced code blocks (any language tag) joined, else the raw text;
    DONE markers stripped."""
    blocks = CODE_FENCE.findall(text)
    code = "\n".join(blocks) if blocks else text
    lines = [ln for ln in code.splitlines() if ln.strip() != "DONE"]
    return "\n".join(lines).strip()


def run_suite(code, suite_id, timeout_sec=45):
    """Return (passed, summary). Runs tests in an isolated child process."""
    if suite_id not in SUITES:
        return False, f"unknown suite {suite_id!r}"
    suite = SUITES[suite_id]
    program = code + "\n\n" + suite["tests"] + "\n\n_run_tests()\n"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run([sys.executable, "-B", str(path)],
                                    capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if result.returncode == 0:
            return True, "ok"
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        return False, (tail[-1][:120] if tail else f"exit={result.returncode}")


def selftest():
    for suite_id, suite in sorted(SUITES.items()):
        if suite.get("buggy") is not None:
            buggy_ok, _ = run_suite(suite["buggy"], suite_id)
            if buggy_ok:
                print(f"selftest fail: buggy {suite_id} passed; suite is not discriminating")
                return 2
        if "reference" not in suite:
            print(f"selftest fail: {suite_id} has no reference to prove satisfiability")
            return 2
        ref_ok, _ = run_suite(suite["reference"], suite_id)
        if not ref_ok:
            print(f"selftest fail: reference {suite_id} did not pass")
            return 2
    print(f"selftest ok: {len(SUITES)} suites verified (buggy rejected where defined)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact", nargs="?", help="artifact file to check")
    parser.add_argument("--suite", required=False, help="suite id")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--timeout-sec", type=float, default=45)
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.suite:
        parser.error("--suite is required without --selftest")
    if not args.artifact:
        parser.error("artifact file is required without --selftest")
    if args.suite not in SUITES:
        print("infra error: unknown suite", file=sys.stderr)
        return 2
    try:
        text = Path(args.artifact).read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        print(f"infra error: {error}", file=sys.stderr)
        return 2
    code = extract_code(text)
    if not code:
        print("fail no-code")
        return 1
    passed, summary = run_suite(code, args.suite, args.timeout_sec)
    print(("ok " if passed else "fail ") + summary)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

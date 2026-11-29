#!/usr/bin/env python3
"""把核跑热:空转几秒,让降了频的 CPU 升上来,再开始计时。用法: python3 warm.py [秒]"""
import math
import sys
import time

end = time.perf_counter() + float(sys.argv[1] if len(sys.argv) > 1 else 8)
x = 0.0
while time.perf_counter() < end:
    x += math.sqrt(x + 1.0) - math.sqrt(x + 0.5)

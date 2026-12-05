"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Select the simulator adapter for a FAR evaluation run.
"""



def load_benchmark(name, simulator, output, orders):
    if name == "LIBERO":
        from .libero import Libero
        return Libero(simulator, output)
    from .robotwin import RoboTwin
    return RoboTwin(simulator, output, orders)

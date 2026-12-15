"""Sokoban: reference rules, level generator, and bindings to the C++ sim.

    soko.rules     parse levels, step, level files (the reference, stdlib only)
    soko.search    slow push-optimal BFS solver (reference side, stdlib only)
    soko.generate  reverse-play level generator
    soko.env       SokobanEnv: the batched C++ sim + its optimal solver (needs numpy)
"""

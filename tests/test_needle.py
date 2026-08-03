import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, SpectralTarget, MeritFunction, needle_optimization

def test_needle_optimization():
    stack = ThinFilmStack(wavelengths=np.linspace(400, 700, 31))
    stack.add_layer(1.45, 150.0) # initial single layer
    
    # Target: low reflection (anti-reflection)
    target = SpectralTarget(
        quantity="R",
        wavelengths=np.linspace(400, 700, 31),
        target_values=np.zeros(31),
        weight=1.0
    )
    
    merit_fn = MeritFunction(targets=[target], metric="mse")
    
    # Candidates for insertion
    candidates = [2.1, 1.45]
    
    res = needle_optimization(
        stack,
        merit_function=merit_fn,
        candidate_materials=candidates,
        max_iterations=2,
        needle_thickness_nm=2.0
    )
    
    assert "final_merit" in res
    assert "merit_history" in res
    assert len(res["merit_history"]) >= 1

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.merit import MeritFunction
from cuda_thinfilm.optimize import optimize_stack


def needle_optimization(
    stack: ThinFilmStack,
    merit_function: MeritFunction,
    candidate_materials: List[Any],
    max_iterations: int = 5,
    needle_thickness_nm: float = 1.0,
    threshold: float = 1e-4,
    local_method: str = "L-BFGS-B",
) -> Dict[str, Any]:
    """
    Perform Essential Macleod-style needle insertion optimization on the thin-film stack.

    Parameters
    ----------
    stack : ThinFilmStack
        The stack instance to optimize.
    merit_function : MeritFunction
        The merit function instance containing the design targets.
    candidate_materials : list of Any
        Materials to search for needle insertions.
    max_iterations : int, optional
        Maximum number of needle insertion iterations (default: 5).
    needle_thickness_nm : float, optional
        Thickness of the inserted needle in nanometers (default: 1.0).
    threshold : float, optional
        Minimum relative improvement in the merit index to accept insertion (default: 1e-4).
    local_method : str, optional
        Local optimization method for refinement (default: 'L-BFGS-B').

    Returns
    -------
    result : dict
        Needle optimization summary containing final stack layers and merit progression.
    """
    m_history = [merit_function.evaluate(stack)]

    for iteration in range(max_iterations):
        current_merit = m_history[-1]

        # 1. Determine active layer boundaries
        layer_positions = [0.0]
        for layer in stack.layers:
            layer_positions.append(layer_positions[-1] + layer["thickness_nm"])
        total_thickness = layer_positions[-1]

        if total_thickness <= 0.0:
            break

        num_grid_points = min(60, max(20, int(total_thickness // 2.0)))
        scan_z = np.linspace(0.0, total_thickness, num_grid_points)

        best_z = -1.0
        best_mat = None
        best_merit = current_merit
        best_split_idx = -1

        orig_layers = [dict(layer) for layer in stack.layers]
        num_orig_layers = len(stack.layers)

        # Iterate over candidate materials using 1 batched call per material
        for mat in candidate_materials:
            # Gather valid scan points where mat != current layer mat
            valid_z = []
            valid_layer_indices = []
            valid_d1 = []
            valid_d2 = []

            for z in scan_z:
                layer_idx = 0
                for j in range(num_orig_layers):
                    if layer_positions[j] <= z <= layer_positions[j + 1]:
                        layer_idx = j
                        break

                curr_mat = stack.layers[layer_idx]["material"]
                if str(mat) == str(curr_mat):
                    continue

                d1 = z - layer_positions[layer_idx]
                d2 = layer_positions[layer_idx + 1] - z

                valid_z.append(z)
                valid_layer_indices.append(layer_idx)
                valid_d1.append(d1)
                valid_d2.append(d2)

            if not valid_z:
                continue

            num_candidates = len(valid_z)

            # Build expanded template stack structure (3 sublayers per original layer)
            expanded_template = []
            for layer in orig_layers:
                expanded_template.append(
                    {
                        "material": layer["material"],
                        "thickness_nm": 0.0,
                        "packing_density": layer.get("packing_density", 1.0),
                        "roughness_nm": layer.get("roughness_nm", 0.0),
                    }
                )
                expanded_template.append(
                    {
                        "material": mat,
                        "thickness_nm": 0.0,
                        "packing_density": 1.0,
                        "roughness_nm": 0.0,
                    }
                )
                expanded_template.append(
                    {
                        "material": layer["material"],
                        "thickness_nm": 0.0,
                        "packing_density": layer.get("packing_density", 1.0),
                        "roughness_nm": layer.get("roughness_nm", 0.0),
                    }
                )

            # Create candidate thickness matrix of shape (num_candidates, 3 * num_orig_layers)
            thick_matrix = np.zeros((num_candidates, 3 * num_orig_layers), dtype=float)
            for c_idx in range(num_candidates):
                l_idx = valid_layer_indices[c_idx]
                d1_val = valid_d1[c_idx]
                d2_val = valid_d2[c_idx]

                for j in range(num_orig_layers):
                    if j == l_idx:
                        thick_matrix[c_idx, 3 * j] = d1_val
                        thick_matrix[c_idx, 3 * j + 1] = needle_thickness_nm
                        thick_matrix[c_idx, 3 * j + 2] = d2_val
                    else:
                        thick_matrix[c_idx, 3 * j] = orig_layers[j]["thickness_nm"]

            stack.set_layers(expanded_template)
            merits = merit_function.evaluate_batch(stack, thick_matrix, keep_on_gpu=False)

            c_best_idx = int(np.argmin(merits))
            c_best_merit = float(merits[c_best_idx])

            if c_best_merit < best_merit:
                best_merit = c_best_merit
                best_z = valid_z[c_best_idx]
                best_mat = mat
                best_split_idx = valid_layer_indices[c_best_idx]

            stack.set_layers(orig_layers)

        # 3. Accept needle insertion if improvement > threshold
        if best_merit < current_merit - threshold:
            temp_layers = []
            for j, layer in enumerate(stack.layers):
                if j == best_split_idx:
                    d1 = best_z - layer_positions[j]
                    d2 = layer_positions[j + 1] - best_z

                    if d1 > 0.1:
                        temp_layers.append(
                            {
                                "material": layer["material"],
                                "thickness_nm": d1,
                                "packing_density": layer.get("packing_density", 1.0),
                                "roughness_nm": layer.get("roughness_nm", 0.0),
                            }
                        )
                    temp_layers.append(
                        {
                            "material": best_mat,
                            "thickness_nm": needle_thickness_nm,
                            "packing_density": 1.0,
                            "roughness_nm": 0.0,
                        }
                    )
                    if d2 > 0.1:
                        temp_layers.append(
                            {
                                "material": layer["material"],
                                "thickness_nm": d2,
                                "packing_density": layer.get("packing_density", 1.0),
                                "roughness_nm": layer.get("roughness_nm", 0.0),
                            }
                        )
                else:
                    temp_layers.append(dict(layer))
            stack.set_layers(temp_layers)

            # Local refinement
            bounds = [(0.0, 500.0) for _ in range(len(stack.layers))]
            optimize_stack(
                stack=stack, bounds=bounds, method=local_method, merit_function=merit_function
            )

            # Post-processing: Remove thin layers (< 0.2 nm)
            refined_layers = [dict(layer) for layer in stack.layers if layer["thickness_nm"] >= 0.2]

            # Merge adjacent same-material layers
            merged_layers = []
            for layer in refined_layers:
                if len(merged_layers) == 0:
                    merged_layers.append(layer)
                else:
                    last_layer = merged_layers[-1]
                    if str(last_layer["material"]) == str(layer["material"]):
                        last_layer["thickness_nm"] += layer["thickness_nm"]
                    else:
                        merged_layers.append(layer)
            stack.set_layers(merged_layers)

            # Refine merged stack
            bounds = [(0.0, 500.0) for _ in range(len(stack.layers))]
            optimize_stack(
                stack=stack, bounds=bounds, method=local_method, merit_function=merit_function
            )

            m_new = merit_function.evaluate(stack)
            m_history.append(m_new)
        else:
            break

    return {
        "final_merit": m_history[-1],
        "merit_history": m_history,
        "iterations": len(m_history) - 1,
        "layers": [dict(layer) for layer in stack.layers],
    }

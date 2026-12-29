"""Flux normalization, dual vectors and generator eigenmode classification."""
import numpy as np
from numba import jit
from scipy.linalg import eig


@jit(nopython=True, cache=True)
def symplectic_inner_product(Y1, Y2, N):
    """Evaluate Y1^dagger J Y2."""
    Y1_up = Y1[:N]
    Y1_down = Y1[N:]
    Y2_up = Y2[:N]
    Y2_down = Y2[N:]

    inner_prod = 0.0 + 0.0j
    for i in range(N):
        inner_prod += np.conj(Y1_up[i]) * Y2_down[i] - np.conj(Y1_down[i]) * Y2_up[i]

    return inner_prod


@jit(nopython=True, cache=True)
def symplectic_conjugate(v, N):
    """Return v^dagger J."""
    v_up = v[:N]
    v_down = v[N:]

    result = np.zeros(2 * N, dtype=np.complex128)
    for i in range(N):
        result[i] = -np.conj(v_down[i])
        result[i + N] = np.conj(v_up[i])

    return result


@jit(nopython=True, cache=True)
def normalize_eigenvectors(eigenvectors, N):
    """Normalize columns on the first N (field) components."""
    for i in range(eigenvectors.shape[1]):
        norm = 0.0
        for j in range(N):
            norm += np.abs(eigenvectors[j, i]) ** 2
        norm = np.sqrt(norm)

        for j in range(eigenvectors.shape[0]):
            eigenvectors[j, i] /= norm

    return eigenvectors


@jit(nopython=True, cache=True)
def compute_j_values(zero_eigenvectors, N):
    """Evaluate the flux -i Y^dagger J Y."""
    j_values = np.zeros(zero_eigenvectors.shape[1], dtype=np.float64)

    for i in range(zero_eigenvectors.shape[1]):
        Y = zero_eigenvectors[:, i]
        j_val = -1j * symplectic_inner_product(Y, Y, N)
        j_values[i] = np.real(j_val)

    return j_values


def diagonalize_and_classify(G, N, tol=1e-9):
    """Split generator eigenvectors by decay exponent, then propagating flux.

    Negative and positive real parts correspond to right and left decay.
    Inside the tolerance window, use the current sign to assign direction.
    """
    eigenvalues, eigenvectors = eig(G)

    eigenvectors = normalize_eigenvectors(eigenvectors, N)
    real_parts = np.real(eigenvalues)

    neg_mask = real_parts < -tol
    pos_mask = real_parts > tol
    zero_mask = np.abs(real_parts) <= tol

    neg_eigenvalues = eigenvalues[neg_mask]
    neg_eigenvectors = eigenvectors[:, neg_mask]

    pos_eigenvalues = eigenvalues[pos_mask]
    pos_eigenvectors = eigenvectors[:, pos_mask]

    zero_eigenvalues = eigenvalues[zero_mask]
    zero_eigenvectors = eigenvectors[:, zero_mask]

    neg_sort_indices = np.argsort(np.real(neg_eigenvalues))
    K_plus_decay = neg_eigenvalues[neg_sort_indices]
    A_plus_decay = neg_eigenvectors[:, neg_sort_indices]

    pos_sort_indices = np.argsort(-np.real(pos_eigenvalues))
    K_minus_decay = pos_eigenvalues[pos_sort_indices]
    A_minus_decay = pos_eigenvectors[:, pos_sort_indices]

    j_values = compute_j_values(zero_eigenvectors, N)

    zero_eigenvectors_flux_norm = zero_eigenvectors.copy()
    nonzero_j_mask = np.abs(j_values) > tol
    zero_eigenvectors_flux_norm[:, nonzero_j_mask] /= np.sqrt(np.abs(j_values[nonzero_j_mask]))

    j_pos_mask = j_values > tol
    j_neg_mask = j_values < -tol

    j_pos_values = j_values[j_pos_mask]
    j_pos_sort_indices = np.argsort(j_pos_values)

    K_plus_bloch = zero_eigenvalues[j_pos_mask][j_pos_sort_indices]
    A_plus_bloch = zero_eigenvectors_flux_norm[:, j_pos_mask][:, j_pos_sort_indices]

    j_neg_values = j_values[j_neg_mask]
    j_neg_sort_indices = np.argsort(-j_neg_values)

    K_minus_bloch = zero_eigenvalues[j_neg_mask][j_neg_sort_indices]
    A_minus_bloch = zero_eigenvectors_flux_norm[:, j_neg_mask][:, j_neg_sort_indices]

    result_dict = {
        "K_plus_decay": K_plus_decay,
        "A_plus_decay": A_plus_decay,
        "K_minus_decay": K_minus_decay,
        "A_minus_decay": A_minus_decay,
        "K_plus_bloch": K_plus_bloch,
        "A_plus_bloch": A_plus_bloch,
        "K_minus_bloch": K_minus_bloch,
        "A_minus_bloch": A_minus_bloch,
    }

    return result_dict


def compute_dual_vectors(A_decay_1, A_decay_2, A_bloch, N, is_bloch=True):
    """Build the flux dual, pairing evanescent partners across sectors."""
    if is_bloch:
        n_bloch = A_bloch.shape[1]
        A_sharp_bloch = np.zeros((n_bloch, 2 * N), dtype=np.complex128)

        for i in range(n_bloch):
            v = A_bloch[:, i]
            denominator = symplectic_inner_product(v, v, N)
            v_dag_J = symplectic_conjugate(v, N)

            for k in range(2 * N):
                A_sharp_bloch[i, k] = v_dag_J[k] / denominator

        return None, A_sharp_bloch

    else:
        n_decay = A_decay_1.shape[1]
        A_sharp_decay = np.zeros((n_decay, 2 * N), dtype=np.complex128)

        for i in range(n_decay):
            v1 = A_decay_1[:, i]
            v2 = A_decay_2[:, i]

            denominator = symplectic_inner_product(v2, v1, N)
            v2_dag_J = symplectic_conjugate(v2, N)

            for k in range(2 * N):
                A_sharp_decay[i, k] = v2_dag_J[k] / denominator

        return A_sharp_decay, None


def build_dual_space(result_dict, N):
    """Order each sector as evanescent followed by propagating modes."""
    A_plus_decay = result_dict["A_plus_decay"]
    A_minus_decay = result_dict["A_minus_decay"]
    A_plus_bloch = result_dict["A_plus_bloch"]
    A_minus_bloch = result_dict["A_minus_bloch"]

    if A_plus_decay.shape[1] != A_minus_decay.shape[1]:
        print(f"Mismatched decay dimensions {A_plus_decay.shape} vs {A_minus_decay.shape}")

    if A_plus_bloch.shape[1] != A_minus_bloch.shape[1]:
        print(f"Mismatched Bloch dimensions {A_plus_bloch.shape} vs {A_minus_bloch.shape}")

    A_sharp_plus_decay, _ = compute_dual_vectors(
        A_plus_decay, A_minus_decay, None, N, is_bloch=False
    )
    A_sharp_plus_bloch = compute_dual_vectors(None, None, A_plus_bloch, N, is_bloch=True)[1]

    A_sharp_minus_decay, _ = compute_dual_vectors(
        A_minus_decay, A_plus_decay, None, N, is_bloch=False
    )
    A_sharp_minus_bloch = compute_dual_vectors(None, None, A_minus_bloch, N, is_bloch=True)[1]

    A_plus = np.hstack([A_plus_decay, A_plus_bloch])
    A_minus = np.hstack([A_minus_decay, A_minus_bloch])

    A_sharp_plus = np.vstack([A_sharp_plus_decay, A_sharp_plus_bloch])
    A_sharp_minus = np.vstack([A_sharp_minus_decay, A_sharp_minus_bloch])

    NE = A_plus_decay.shape[1]
    NB = A_plus_bloch.shape[1]

    return A_plus, A_minus, A_sharp_plus, A_sharp_minus, NE, NB


@jit(nopython=True, cache=True)
def gen_free_space(n_bottom, n_top, epsilon, omega):
    """Return the free-lead bases and their duals."""
    N = n_top - n_bottom + 1
    Fp = np.zeros((2 * N, N), dtype=np.complex128)
    Fn = np.zeros((2 * N, N), dtype=np.complex128)
    Fp_sharp = np.zeros((N, 2 * N), dtype=np.complex128)
    Fn_sharp = np.zeros((N, 2 * N), dtype=np.complex128)

    for i in range(N):
        n = i + n_bottom
        Ek = epsilon + n * omega

        if Ek >= 0:
            k = 1j * np.sqrt(Ek)

            Fp[i, i] = 1 / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fp[i + N, i] = k / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fp_sharp[i, i] = k / np.sqrt(np.abs(k)) * (-0.5j) * np.sqrt(2)
            Fp_sharp[i, i + N] = 1 / np.sqrt(np.abs(k)) * (-0.5j) * np.sqrt(2)

            Fn[i, i] = 1 / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fn[i + N, i] = -k / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fn_sharp[i, i] = -k / np.sqrt(np.abs(k)) * (0.5j) * np.sqrt(2)
            Fn_sharp[i, i + N] = 1 / np.sqrt(np.abs(k)) * (0.5j) * np.sqrt(2)

        else:
            k = -np.sqrt(-Ek)

            Fp[i, i] = 1 / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fp[i + N, i] = k / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fp_sharp[i, i] = k / np.sqrt(np.abs(k)) * (-0.5) * np.sqrt(2)
            Fp_sharp[i, i + N] = 1 / np.sqrt(np.abs(k)) * (-0.5) * np.sqrt(2)

            Fn[i, i] = 1 / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fn[i + N, i] = -k / np.sqrt(np.abs(k)) * np.sqrt(0.5)
            Fn_sharp[i, i] = -k / np.sqrt(np.abs(k)) * (0.5) * np.sqrt(2)
            Fn_sharp[i, i + N] = 1 / np.sqrt(np.abs(k)) * (0.5) * np.sqrt(2)

    return Fp, Fn, Fp_sharp, Fn_sharp


def build_medium_from_generator(G, N, tol=1e-9):
    """Classify local generator modes and build the boundary bases."""
    result_dict = diagonalize_and_classify(G, N, tol=tol)
    return medium_from_modes(result_dict, N)


def medium_from_modes(result_dict, N):
    """Construct the same interface basis for transfer and generator modes."""
    A_plus, A_minus, A_sharp_plus, A_sharp_minus, NE, NB = build_dual_space(result_dict, N)

    K_plus_decay = result_dict["K_plus_decay"]
    K_plus_bloch = result_dict["K_plus_bloch"]
    K_minus_decay = result_dict["K_minus_decay"]
    K_minus_bloch = result_dict["K_minus_bloch"]

    K_plus = np.concatenate([K_plus_decay, K_plus_bloch])
    K_minus = np.concatenate([K_minus_decay, K_minus_bloch])

    return {
        "A_plus": A_plus,
        "A_minus": A_minus,
        "A_sharp_plus": A_sharp_plus,
        "A_sharp_minus": A_sharp_minus,
        "modes": result_dict,
        "K_plus": K_plus,
        "K_minus": K_minus,
        "K_plus_bloch": K_plus_bloch,
        "K_minus_bloch": K_minus_bloch,
        "NE": NE,
        "NB": NB,
        "N": N,
    }


def build_free_medium(n_bottom, n_top, epsilon, omega):
    N = n_top - n_bottom + 1
    Fp, Fn, Fp_sharp, Fn_sharp = gen_free_space(n_bottom, n_top, epsilon, omega)
    return {
        "A_plus": Fp,
        "A_minus": Fn,
        "A_sharp_plus": Fp_sharp,
        "A_sharp_minus": Fn_sharp,
        "K_plus": None,
        "K_minus": None,
        "K_plus_bloch": None,
        "K_minus_bloch": None,
        "NE": None,
        "NB": None,
        "N": N,
    }

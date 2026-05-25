"""
Dans un premier temps j'ai essaye de coder le programme en me basant sur l'article scientifique 
et les differentes ressources presentes sur le web, puis avec l'aide de l'intelligence artificielle
j'ai perfectionné le code, corrigé les erreurs et fais en sorte d'avoir une version plus propre et plus rapide.

Dans ce projet, j'etudie un systeme RIS pour voir si on peut ameliorer
la transmission entre les utilisateurs et la station de base.

L'idee du programme est de regler les phases de la surface RIS pour que
le canal global soit meilleur. Ensuite je calcule le cout, le gradient,
la direction de descente et je mets a jour les phases jusqu'a obtenir
un meilleur debit.

Je me suis inspire d'un article scientifique sur l'optimisation conjointe
du beamforming et des coefficients de reflexion dans les communications
assistees par RIS.
"""

import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
#  PARAMETRES DE MON PROJET
# ==============================================================================
SEED     = 42      # pour la reproductibilite des resultats
L        = 16      # nombre d'antennes a la station de base
N_SIDE   = 20      # taille d'un cote de la grille RIS, donc N = N_SIDE^2
N        = N_SIDE ** 2
M        =  3      # nombre d'utilisateurs pris dans la simulation
SNR_dB   = 20      # niveau de SNR choisi pour tester le systeme
K_rice   = 10      # facteur de Rice pour gerer la partie trajet direct
KMAX     = 1000    # nombre maximum d'iterations
EPS      = 1e-3    # seuil pour dire que l'algorithme a converge
USE_BFGS = True

# Ici je fixe des pertes de trajet simples pour garder un ordre de grandeur coherent
PL_B = 0.20   # attenuation entre les utilisateurs et le RIS
PL_C = 0.50   # attenuation entre le RIS et la station de base

# Parametres utilises pour la recherche de pas de type Armijo
MU0  = 1.0   # pas de depart
BETA = 0.5   # reduction du pas si la condition n'est pas verifiee
NU   = 1e-2  # constante de la condition d'Armijo
# ==============================================================================

np.random.seed(SEED)
sigma2 = 1.0 
Pm     = np.full(M, 10 ** (SNR_dB / 10) / M)

# ==============================================================================
#  GEOMETRIE DU SYSTEME
# ==============================================================================
lam   = 0.030   # longueur d'onde 30 mm
d_ant = lam / 2 #distance entre les elements du RIS et les antennes de la sb

# Je place ici les antennes de la station de base sur une ligne
bs_pos = np.array([[i * d_ant, 0.0, 15.0] for i in range(L)])  # (L,3)

# Je place le RIS comme une grille carree
ris_pos = np.array(
    [[ix * d_ant, 60.0, 15.0 + iz * d_ant]
     for iz in range(N_SIDE) for ix in range(N_SIDE)]
)  # (N,3)

# Positions des utilisateurs dans le scenario de l'ex1 de l'article
user_pos = np.array([
    [ 30.0, 50.0,  5.0],
    [  0.0, 50.0,  0.0],
    [-20.0, 55.0,  0.0],
])  # (M,3)

if N != N_SIDE ** 2:
    raise ValueError("N doit etre egal a N_SIDE ** 2 pour former la grille RIS.")

if M > len(user_pos):
    raise ValueError(f"M={M} depasse le nombre de positions utilisateurs disponibles ({len(user_pos)}).")

user_pos = user_pos[:M]

# ==============================================================================
#  VECTEUR DIRECTEUR
# ==============================================================================
def steering_vec(rx_pos, src_pos):
    """Cette fonction calcule le vecteur directeur entre une source
    et un reseau d'antennes ou d'elements.

    rx_pos  : positions des elements du reseau
    src_pos : position de la source
    Retourne : un vecteur complexe de taille K
    """
    diff  = src_pos - rx_pos                          # (K,3)
    dist  = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-12
    u     = diff / dist                               # direction normalisee
    phase = (2 * np.pi / lam) * (u * rx_pos).sum(axis=1)
    return np.exp(1j * phase)                         # (K,)

# ==============================================================================
#  CONSTRUCTION DES CANAUX
# ==============================================================================
def rician_geo(rx_pos, tx_pos_list, K, pl_scalar):
    """Cette fonction construit un canal de type Rician avec une partie
    deterministe et une partie aleatoire.

    pl_scalar : perte de trajet choisie pour le lien
    Retourne  : une matrice complexe de taille (rows, cols)
    """
    rows = len(rx_pos)
    cols = len(tx_pos_list)
    H    = np.zeros((rows, cols), dtype=complex)
    for j in range(cols):
        a_los  = steering_vec(rx_pos, tx_pos_list[j])   # partie trajet direct du canal
        nlos   = (np.random.randn(rows) + 1j * np.random.randn(rows)) / np.sqrt(2)
        h_col  = (np.sqrt(K / (K + 1)) * a_los
                  + np.sqrt(1.0 / (K + 1)) * nlos)
        # Je normalise le canal pour garder une puissance moyenne correcte
        H[:, j] = np.sqrt(pl_scalar) * h_col / np.sqrt(rows)
    return H

# ==============================================================================
#  CANAUX DE MON SYSTEME
# ==============================================================================
# Dans ce cas je bloque le lien direct entre l'utilisateur et la station de base
A = np.zeros((L, M), dtype=complex)

# Canal entre les utilisateurs et le RIS
B = rician_geo(ris_pos, user_pos, K_rice, PL_B)

# Canal entre le RIS et la station de base
C = rician_geo(bs_pos, ris_pos, K_rice, PL_C)

# Le canal global depend du lien direct et du passage par le RIS
def get_H(theta):
    """H = A + C * diag(exp(j*theta)) * B   shape (L, M)"""
    return A + C @ (np.exp(1j * theta)[:, None] * B)

# Cette fonction calcule le cout que l'algorithme cherche a minimiser
def cost(theta):
    H      = get_H(theta)
    norms2 = np.sum(np.abs(H) ** 2, axis=0)          # (M,)
    trR    = float(Pm @ norms2) + L * sigma2
    ratios = np.clip(Pm * norms2 / trR, 0.0, 1 - 1e-12)
    return float(np.sum(np.log2(1.0 - ratios)))

def sum_rate(theta):
    return -cost(theta)

# Ici je calcule le gradient exact pour savoir dans quel sens modifier les phases
def gradient(theta):
    """Je calcule ici le gradient du cout par rapport aux phases theta.

    Le but est de savoir comment changer chaque phase du RIS pour faire
    baisser le cout et donc ameliorer le debit du systeme.
    """
    H      = get_H(theta)                              # (L, M)
    norms2 = np.sum(np.abs(H) ** 2, axis=0)           # ||hm||², shape (M,)
    trR    = float(Pm @ norms2) + L * sigma2           # scalaire

    Tv = np.exp(1j * theta)                            # (N,)

    # Cette matrice intermediaire m'aide a ecrire le gradient plus simplement
    Q = (H * Pm[None, :]) @ B.conj().T                # (L, N)

    # Je recupere seulement la diagonale utile pour la formule
    CHQ_diag = np.diag(C.conj().T @ Q)                # (N,)  — sans Tv

    grad = np.zeros(N)
    for m in range(M):
        hm    = H[:, m]                                # (L,)
        denom = trR - Pm[m] * norms2[m]               # scalaire > 0

        # Projection du canal sur la matrice C
        CHhm = C.conj().T @ hm                         # (N,)

        # Cette expression correspond au terme principal du gradient
        inner = Tv * (B[:, m] * np.conj(CHhm)
                      - (norms2[m] / trR) * np.conj(CHQ_diag))

        grad += Pm[m] / denom * np.imag(inner)

    return (2.0 / np.log(2.0)) * grad

# Cette fonction cherche automatiquement un bon pas de mise a jour
def armijo(theta, direction, grad, J0,
           mu0=MU0, beta=BETA, nu=NU, max_ls=50):
    mu = mu0
    gd = float(grad @ direction)
    for _ in range(max_ls):
        if cost(theta + mu * direction) - J0 <= nu * mu * gd:
            return mu
        mu *= beta
    return mu

# Cette partie sert a accelerer la convergence avec une mise a jour de type BFGS
def bfgs_update(D, mu, d, g_old, g_new):
    """
    Cette fonction met a jour la matrice D qui sert a trouver
    une meilleure direction de descente que la descente classique.
    """
    dTg_old = float(d @ g_old)
    dTg_new = float(d @ g_new)

    if dTg_new <= 0.8 * dTg_old: # condition pour limiter les effets de la mise a jour BFGS
        xi = 1.0
    else:
        xi = 0.8 * dTg_old / dTg_new if abs(dTg_new) > 1e-12 else 1.0

    gk  = xi * (g_new - g_old) - mu * (1.0 - xi) * g_old
    tau = mu * float(gk @ d)

    if abs(tau) < 1e-14:
        return D

    I     = np.eye(N)
    tmp   = I - tau * mu * np.outer(d, gk)
    return tmp @ D @ tmp.T + tau * mu ** 2 * np.outer(d, d) # correction de la matrice D

# Boucle principale de mon optimisation
def optimize():
    theta = np.zeros(N)
    D     = np.eye(N)

    SR_hist   = []
    grad_hist = []
    time_hist = []

    SR0  = sum_rate(theta)
    g0   = gradient(theta)
    eps0 = np.linalg.norm(g0)
    t0   = time.perf_counter()

    label = "BFGS amorti" if USE_BFGS else "Steepest Descent"
    print(f"\n{'='*60}")
    print(f"  RIS Optimisation — {label}")
    print(f"  L={L} ant. | N={N} ({N_SIDE}x{N_SIDE}) | M={M} | SNR={SNR_dB} dB")
    print(f"{'='*60}")
    print(f"  Debit initial : {SR0:.3f} bps/Hz\n")

    converged = False
    for k in range(KMAX):
        g     = gradient(theta)
        gnorm = np.linalg.norm(g)
        SR    = sum_rate(theta)
        SR_hist.append(SR)
        grad_hist.append(gnorm)
        time_hist.append(time.perf_counter() - t0)

        if k % 50 == 0 or gnorm / eps0 <= EPS:
            print(f"  k={k:4d} | ||g||/||g0||={gnorm/eps0:.2e} | SR={SR:.4f} bps/Hz")

        if gnorm / eps0 <= EPS:
            converged = True
            break

        # Je choisis ici la direction dans laquelle je vais modifier theta
        if USE_BFGS:
            d = -(D @ g)
            if float(g @ d) >= 0.0:
                d = -g
                D = np.eye(N)
        else:
            d = -g

        # Je cherche ensuite une taille de pas convenable
        J0        = cost(theta)
        mu        = armijo(theta, d, g, J0)
        theta_new = theta + mu * d

        # Si BFGS est active, je mets aussi a jour la matrice D
        if USE_BFGS:
            g_new = gradient(theta_new)
            D     = bfgs_update(D, mu, d, g, g_new)

        theta = theta_new

    SR_final = sum_rate(theta)
    status   = "Converge" if converged else "Iterations max atteintes"
    print(f"\n  {status}")
    print(f"  Debit final : {SR_final:.3f} bps/Hz")
    print(f"  Gain RIS    : +{SR_final - SR0:.3f} bps/Hz")
    print(f"  Iterations  : {k + 1}")
    print(f"  Duree       : {time_hist[-1]:.3f} s")
    print(f"{'='*60}\n")
    return theta, SR_hist, grad_hist, time_hist, SR0, SR_final

# Cette fonction calcule le SINR final avec un beamforming MVDR
def sinr_mvdr(theta):
    H  = get_H(theta)
    R  = sigma2 * np.eye(L) + (H * Pm[None, :]) @ H.conj().T
    Ri = np.linalg.inv(R)
    sinrs = []
    for m in range(M):
        hm    = H[:, m]
        q     = float(np.real(hm.conj() @ Ri @ hm))
        gamma = Pm[m] / max(1.0 / q - Pm[m], 1e-12)
        sinrs.append(10 * np.log10(gamma))
    return sinrs

# Ici je lance l'optimisation puis je compare avant et apres
theta_opt, SR_hist, grad_hist, time_hist, SR0, SR_final = optimize()
sinr_0   = sinr_mvdr(np.zeros(N))
sinr_opt = sinr_mvdr(theta_opt)

# Enfin je fais plusieurs figures pour visualiser les resultats
label = "BFGS amorti" if USE_BFGS else "Steepest Descent"
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle(
    f"RIS — {label}  |  L={L}, N={N} ({N_SIDE}²), M={M}, SNR={SNR_dB} dB\n",
    fontsize=11, fontweight='bold'
)

ax = axes[0, 0]
ax.plot(SR_hist, 'steelblue', lw=2)
ax.axhline(SR0,      color='gray',   ls='--', label=f'Initial : {SR0:.2f} bps/Hz')
ax.axhline(SR_final, color='tomato', ls='--', label=f'Final   : {SR_final:.2f} bps/Hz')
ax.set_xlabel('Iterations'); ax.set_ylabel('Debit somme (bps/Hz)')
ax.set_title('Convergence — debit somme')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.plot(time_hist, SR_hist, 'seagreen', lw=2)
ax.axhline(SR0,      color='gray',   ls='--', label=f'Initial : {SR0:.2f} bps/Hz')
ax.axhline(SR_final, color='tomato', ls='--', label=f'Final   : {SR_final:.2f} bps/Hz')
ax.set_xlabel('Duree (s)'); ax.set_ylabel('Debit somme (bps/Hz)')
ax.set_title('Convergence — debit somme vs duree')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0, 2]
ax.semilogy(grad_hist, 'darkorange', lw=2)
ax.set_xlabel('Iterations'); ax.set_ylabel('||grad J||')
ax.set_title('Norme du gradient')
ax.grid(alpha=0.3, which='both')

ax = axes[1, 0]
grid = (theta_opt % (2 * np.pi)).reshape(N_SIDE, N_SIDE)
im   = ax.imshow(grid, cmap='hsv', vmin=0, vmax=2 * np.pi)
plt.colorbar(im, ax=ax, label='Phase (rad)')
ax.set_title(f'Phases RIS ({N_SIDE}×{N_SIDE})')
ax.set_xlabel('Colonne'); ax.set_ylabel('Ligne')

ax = axes[1, 1]
x = np.arange(M); w = 0.35
ax.bar(x - w/2, sinr_0,   w, label='Sans optim.', color='steelblue', alpha=0.85)
ax.bar(x + w/2, sinr_opt, w, label='RIS optimise', color='tomato',   alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([f'User {m+1}' for m in range(M)])
ax.set_ylabel('SINR MVDR (dB)'); ax.set_title('SINR avant / apres')
ax.legend(); ax.grid(alpha=0.3, axis='y')

ax = axes[1, 2]
ax.plot(time_hist, grad_hist, 'purple', lw=2)
ax.set_xlabel('Duree (s)'); ax.set_ylabel('||grad J||')
ax.set_title('Norme du gradient vs duree')
ax.grid(alpha=0.3)

plt.tight_layout()
output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)
out = output_dir / "ris_results.png"
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Figure sauvegardee -> {out}")

import librosa
import scipy.signal
import scipy.sparse
import numpy as np
import matplotlib.pyplot as plt
import datetime

# Majorization-Minimization optimization parameters
eta_al1, eta_al2, eta_be1, eta_be2 = 1, 1, 1, 1
lmd = 0.5

eta_al = eta_al1 + eta_al2
eta_be = eta_be1 + eta_be2

numepoch = 1000
eps = 1e-4
F = np.zeros(numepoch)

# Local function
def h_KL(a, b):
    KL = a*(np.log(a/b)) - a + b
    KL[a == 0] = 0
    return np.sum(KL)

def h_RenyiEntropy(S, alpha):
    S = np.asarray(S, dtype=np.float64)
    total_energy = np.sum(S)
    P = S / total_energy
    P_nonzero = P[P > 0]
    return (1.0/(1.0 - alpha)) * np.log2(np.sum(P_nonzero**alpha))

# Read audio file
audiofile = 'audio.mp3'
y, fs = librosa.load(audiofile, sr=None, mono=True, offset=0.0, duration=20.0)

# STFT
df = 5
W_1 = round(fs/df)
W_1 = W_1 + 1 if W_1 % 2 == 1 else W_1
H_1 = round(0.25*W_1)
F_1, T_1, X_1 = scipy.signal.stft(y, fs=fs, window='hann', nperseg=W_1, noverlap=W_1-H_1,
                                  detrend=False, return_onesided=True, boundary='zeros',
                                  padded=True, scaling='spectrum')
X_1 = X_1*np.sum(scipy.signal.get_window('hann', W_1, fftbins=True))

dt = 0.02
W_2 = round(fs*dt)
W_2 = W_2 + 1 if W_2 % 2 == 1 else W_2
H_2 = round(0.5*W_2)
F_2, T_2, X_2 = scipy.signal.stft(y, fs=fs, window='hann', nperseg=W_2, noverlap=W_2-H_2,
                                  detrend=False, return_onesided=True, boundary='zeros',
                                  padded=True)
X_2 = X_2*np.sum(scipy.signal.get_window('hann', W_2, fftbins=True))

# Cost matrix
M_1 = len(F_1)
M_2 = len(F_2)
N_1 = len(T_1)
N_2 = len(T_2)
M = M_1
N = N_2
d_t = (W_1 + W_2)/(2*H_2)
c_t = H_1/H_2
d_f = 4*(M_1 - 1)*(1/W_1 + 1/W_2)
c_f = (M_1 - 1)/(M_2 - 1)
I = M_1*N_1
J = M_2*N_2
K = M*N

row = []
col = []
c_1 = []
for m_1 in range(M_1):
    for n_1 in range(N_1):
        s_1 = m_1 + n_1*M_1

        n = np.arange(np.ceil(n_1*c_t - d_t), np.floor(n_1*c_t + d_t) + 1, dtype=int)
        idx_valid = (n >= 0) & (n < N_2)
        n = n[idx_valid]

        s = m_1 + n*M_1
        c_1.extend((n_1/(N_1 - 1) - n/(N - 1))**2)
        #c_1.extend((T_1[n_1] - T_2[n]) ** 2)
        row.extend(np.repeat(s_1, len(n)))
        col.extend(s)
row = np.array(row)
col = np.array(col)
c_1 = np.array(c_1)
idx_sort = np.lexsort((col, row))
row = row[idx_sort]
col = col[idx_sort]
c_1 = c_1[idx_sort]
D_al = scipy.sparse.coo_matrix((np.exp(-c_1/eta_al), (row, col)), shape=(I, K))
D_al.sum_duplicates()
D_al = D_al.tocsr()
D_al.eliminate_zeros()

row_idx = np.repeat(np.arange(I), np.diff(D_al.indptr))
col_idx = D_al.indices
C_al = scipy.sparse.csr_array((-eta_al*np.log(D_al.data), (row_idx, col_idx)), shape=(I, K))

row = []
col = []
c_2 = []
for m_2 in range(M_2):
    for n_2 in range(N_2):
        s_2 = m_2 + n_2*M_2

        m = np.arange(np.ceil(m_2*c_f - d_f), np.floor(m_2*c_f + d_f) + 1, dtype=int)
        #idx_valid = (m >= 0) & (m < M_1)
        idx_valid = (m > 0) & (m < M_1)
        m = m[idx_valid]

        s = m + n_2*M_1
        #c_2.extend((m_2/(M_2 - 1) - m/(M - 1))**2)
        #c_2.extend(((F_2[m_2] - F_1[m])/50) ** 2)
        if m_2 == 0:
            c_2.extend((m_2/(M_2 - 1) - m/(M - 1))**2)
        else:
            c_2_tmp = (1200*np.log2(F_2[m_2]/F_1[m])/100)**2
            c_2.extend(c_2_tmp)

        row.extend(np.repeat(s_2, len(m)))
        col.extend(s)
row = np.array(row)
col = np.array(col)
c_2 = np.array(c_2)
idx_sort = np.lexsort((col, row))
row = row[idx_sort]
col = col[idx_sort]
c_2 = c_2[idx_sort]
D_be = scipy.sparse.coo_matrix((np.exp(-c_2/eta_be), (row, col)), shape=(J, K))
D_be.sum_duplicates()
D_be = D_be.tocsr()
D_be.eliminate_zeros()

row_idx = np.repeat(np.arange(J), np.diff(D_be.indptr))
col_idx = D_be.indices
C_be = scipy.sparse.csr_array((-eta_be*np.log(D_be.data), (row_idx, col_idx)), shape=(J, K))

# Majorization-Minimization optimization
# initial iteration
a = (np.abs(X_1)**2).flatten(order='F')
b = (np.abs(X_2)**2).flatten(order='F')
g = np.ones(K)
I_I = np.ones(I)
I_J = np.ones(J)
I_K = np.ones(K)

A = scipy.sparse.diags_array((a/K)**(eta_al1/eta_al))
B = D_al
C = scipy.sparse.diags_array((g/I)**(eta_al2/eta_al))
T_al = A@B@C

A = scipy.sparse.diags_array((b/K)**(eta_be1/eta_be))
B = D_be
C = scipy.sparse.diags_array((g/J)**(eta_be2/eta_be))
T_be = A@B@C

g = ((1 - lmd)*eta_al2*T_al.T@I_I + lmd*eta_be2*T_be.T@I_J)/((1 - lmd)*eta_al2 + lmd*eta_be2)

U_al = C_al.multiply(T_al).sum() + eta_al1 * h_KL(T_al @ I_K, a) + eta_al2 * h_KL(T_al.T @ I_I, g)
U_be = C_be.multiply(T_be).sum() + eta_be1 * h_KL(T_be @ I_K, b) + eta_be2 * h_KL(T_be.T @ I_J, g)
F_i = (1 - lmd)*U_al + lmd*U_be
eps_k = 10

# remaining iterations
for i in range(numepoch):
    F[i] = F_i
    print("{}, i = {}, F = {}, eps_k = {}".format(datetime.datetime.now(), i, F[i], eps_k))

    A = scipy.sparse.diags_array((a / (T_al @ I_K)) ** (eta_al1 / eta_al))
    B = T_al.multiply(D_al)
    C = scipy.sparse.diags_array((g / (T_al.T @ I_I)) ** (eta_al2 / eta_al))
    T_al = A @ B @ C

    A = scipy.sparse.diags_array((b / (T_be @ I_K)) ** (eta_be1 / eta_be))
    B = T_be.multiply(D_be)
    C = scipy.sparse.diags_array((g / (T_be.T @ I_J)) ** (eta_be2 / eta_be))
    T_be = A @ B @ C

    g = ((1 - lmd) * eta_al2 * T_al.T @ I_I + lmd * eta_be2 * T_be.T @ I_J) / ((1 - lmd) * eta_al2 + lmd * eta_be2)

    U_al = C_al.multiply(T_al).sum() + eta_al1 * h_KL(T_al @ I_K, a) + eta_al2 * h_KL(T_al.T @ I_I, g)
    U_be = C_be.multiply(T_be).sum() + eta_be1 * h_KL(T_be @ I_K, b) + eta_be2 * h_KL(T_be.T @ I_J, g)
    F_i = (1 - lmd) * U_al + lmd * U_be

    eps_k = np.abs((F_i - F[i])/F[i])
    if eps_k < eps:
        break

# Rényi entropy evaluation
print("Rényi entropy: g - {}".format(h_RenyiEntropy(g, alpha=3)))
print("Rényi entropy: a - {}".format(h_RenyiEntropy(a, alpha=3)))
print("Rényi entropy: b - {}".format(h_RenyiEntropy(b, alpha=3)))

# Figure - spectrogram of g
Y_db = 10*np.log10(np.reshape(g, (len(T_2), len(F_1)))).T
fig_1, ax_1 = plt.subplots()
im = ax_1.imshow(Y_db, extent=[T_2[0], T_2[-1], F_1[0], F_1[-1]],
               origin='lower', aspect='auto', cmap='magma', vmin=Y_db.max() - 100, vmax=Y_db.max())
ax_1.set_ylim(0, 4000)
ax_1.set_xlabel("Time [s]")
ax_1.set_ylabel("Frequency [Hz]")
ax_1.set_title("Power spectrogram")
fig_1.colorbar(im, ax=ax_1, label="PSD [dB]")
plt.tight_layout()
plt.show()

# Figure - spectrogram of X1
Y_1_db = 20*np.log10(np.abs(X_1))
fig_1, ax_1 = plt.subplots()
im = ax_1.imshow(Y_1_db, extent=[T_1[0], T_1[-1], F_1[0], F_1[-1]],
               origin='lower', aspect='auto', cmap='magma', vmin=Y_1_db.max() - 100, vmax=Y_1_db.max())
ax_1.set_ylim(0, 4000)
ax_1.set_xlabel("Time [s]")
ax_1.set_ylabel("Frequency [Hz]")
ax_1.set_title("Power spectrogram")
fig_1.colorbar(im, ax=ax_1, label="PSD [dB]")
plt.tight_layout()
plt.show()

# Figure - spectrogram of X2
Y_2_db = 20*np.log10(np.abs(X_2))
fig_2, ax_2 = plt.subplots()
im = ax_2.imshow(Y_2_db, extent=[T_2[0], T_2[-1], F_2[0], F_2[-1]],
               origin='lower', aspect='auto', cmap='magma', vmin=Y_2_db.max() - 100, vmax=Y_2_db.max())
ax_2.set_ylim(0, 4000)
ax_2.set_xlabel("Time [s]")
ax_2.set_ylabel("Frequency [Hz]")
ax_2.set_title("Power spectrogram")
fig_2.colorbar(im, ax=ax_2, label="PSD [dB]")
plt.tight_layout()
plt.show()
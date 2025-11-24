import cupy as cp
import numpy as np
import time

class GPU_GaussianProcessRegressor:
    def __init__(self, kernel, noise_level=1e-5, device=0):
        """
        Inicializar GPR para GPU
        
        Args:
            kernel: función kernel (debe ser compatible con CuPy)
            noise_level: nivel de ruido
            device: ID de GPU a usar
        """
        cp.cuda.Device(device).use()
        self.kernel = kernel
        self.noise_level = noise_level
        self.X_train = None
        self.y_train = None
        self.L_gpu = None
        self.alpha_gpu = None
        
    def fit(self, X, y):
        """
        Entrenamiento en GPU - O(n³) pero acelerado
        """
        self.X_train = cp.asarray(X, dtype=cp.float64)
        self.y_train = cp.asarray(y, dtype=cp.float64).reshape(-1, 1)
        
        n = self.X_train.shape[0]
        print(f"Entrenando GPR en GPU con {n} puntos...")
        
        start_time = time.time()
        
        K_gpu = self.kernel_matrix_gpu(self.X_train, self.X_train)
        kernel_time = time.time()
        print(f"Matriz kernel: {kernel_time - start_time:.2f}s")
        
        K_gpu += self.noise_level * cp.eye(n, dtype=cp.float64)
        
        try:
            self.L_gpu = cp.linalg.cholesky(K_gpu)
        except cp.linalg.LinAlgError:
            K_gpu += 1e-8 * cp.eye(n, dtype=cp.float64)
            self.L_gpu = cp.linalg.cholesky(K_gpu)
        
        cholesky_time = time.time()
        print(f"Cholesky: {cholesky_time - kernel_time:.2f}s")
        
        self.alpha_gpu = cp.linalg.solve(self.L_gpu.T, 
                               cp.linalg.solve(self.L_gpu, self.y_train))
        
        end_time = time.time()
        print(f"Total entrenamiento: {end_time - start_time:.2f}s")
        
    def predict(self, X_test, return_std=False, batch_size=1000):
        """
        Predicción en GPU con procesamiento por lotes para ahorrar memoria
        """
        X_test_gpu = cp.asarray(X_test, dtype=cp.float64)
        
        if not return_std:
            K_star = self.kernel_matrix_gpu(self.X_train, X_test_gpu)
            mean_gpu = K_star.T @ self.alpha_gpu
            return cp.asnumpy(mean_gpu.flatten())
        
        n_test = X_test_gpu.shape[0]
        
        if n_test <= batch_size:
            return self._predict_batch(X_test_gpu)
        else:
            means, stds = [], []
            for i in range(0, n_test, batch_size):
                batch = X_test_gpu[i:i+batch_size]
                mean_batch, std_batch = self._predict_batch(batch)
                means.append(cp.asnumpy(mean_batch))
                stds.append(cp.asnumpy(std_batch))
            
            return np.concatenate(means), np.concatenate(stds)
    
    def _predict_batch(self, X_test_gpu):
        """Predicción para un lote de datos"""
        K_star = self.kernel_matrix_gpu(self.X_train, X_test_gpu)
        
        mean_gpu = K_star.T @ self.alpha_gpu
        
        v = cp.linalg.solve(self.L_gpu, K_star)
        K_starstar = self.kernel_matrix_gpu(X_test_gpu, X_test_gpu)
        
        variance_gpu = cp.diag(K_starstar) - cp.sum(v**2, axis=0)
        variance_gpu = cp.maximum(variance_gpu, 0)  
        std_gpu = cp.sqrt(variance_gpu)
        
        return cp.asnumpy(mean_gpu.flatten()), cp.asnumpy(std_gpu)
    
    def kernel_matrix_gpu(self, X1_gpu, X2_gpu):
        """
        Versión GPU-optimizada del cálculo de matriz de kernel
        """
        
        if hasattr(self.kernel, 'name') and self.kernel.name == 'RBF':
            return self._rbf_kernel_gpu(X1_gpu, X2_gpu)
        else:
            return self._general_kernel_gpu(X1_gpu, X2_gpu)
    
    def _rbf_kernel_gpu(self, X1_gpu, X2_gpu):
        """Kernel RBF altamente optimizado para GPU"""
        X1_norm = cp.sum(X1_gpu**2, axis=1, keepdims=True)
        X2_norm = cp.sum(X2_gpu**2, axis=1)
        
        distances = X1_norm + X2_norm - 2 * X1_gpu @ X2_gpu.T
        
        return self.kernel.variance * cp.exp(-distances / 
                                      (2 * self.kernel.length_scale**2))
    
    def _general_kernel_gpu(self, X1_gpu, X2_gpu):
        """Kernel general para GPU (más lento)"""
        n1, n2 = X1_gpu.shape[0], X2_gpu.shape[0]
        K_gpu = cp.zeros((n1, n2), dtype=cp.float64)
        
        for i in range(n1):
            for j in range(n2):
                K_gpu[i, j] = self.kernel(X1_gpu[i], X2_gpu[j])
        
        return K_gpu


class RBFKernelGPU:
    def __init__(self, length_scale=1.0, variance=1.0):
        self.length_scale = length_scale
        self.variance = variance
        self.name = 'RBF'
    
    def __call__(self, x1, x2):
        """Versión escalar para compatibilidad"""
        x1_cpu = cp.asnumpy(x1) if isinstance(x1, cp.ndarray) else x1
        x2_cpu = cp.asnumpy(x2) if isinstance(x2, cp.ndarray) else x2
        
        squared_distance = np.sum((x1_cpu - x2_cpu)**2)
        return self.variance * np.exp(-squared_distance / 
                                    (2 * self.length_scale**2))

class MaternKernelGPU:
    def __init__(self, length_scale=1.0, variance=1.0, nu=1.5):
        self.length_scale = length_scale
        self.variance = variance
        self.nu = nu
        self.name = 'Matern'
    
    def __call__(self, x1, x2):
        x1_cpu = cp.asnumpy(x1) if isinstance(x1, cp.ndarray) else x1
        x2_cpu = cp.asnumpy(x2) if isinstance(x2, cp.ndarray) else x2
        
        r = np.sqrt(np.sum((x1_cpu - x2_cpu)**2)) / self.length_scale
        
        if self.nu == 1.5:
            return self.variance * (1 + np.sqrt(3)*r) * np.exp(-np.sqrt(3)*r)
        elif self.nu == 2.5:
            return self.variance * (1 + np.sqrt(5)*r + 5*r**2/3) * np.exp(-np.sqrt(5)*r)
        else:
            return self.variance * np.exp(-r)

def benchmark_gpu_vs_cpu():
    """Comparar rendimiento GPU vs CPU"""
    print("=== BENCHMARK GPU vs CPU ===")
    
    n_train = 2000
    n_test = 1000
    d = 5
    
    X_train = np.random.randn(n_train, d)
    y_train = np.sin(X_train[:, 0]) + 0.1 * np.random.randn(n_train)
    X_test = np.random.randn(n_test, d)
    
    kernel = RBFKernelGPU(length_scale=1.0, variance=1.0)
    
    print("\n--- Ejecutando en GPU ---")
    gpu_model = GPU_GaussianProcessRegressor(kernel=kernel)
    
    start_gpu = time.time()
    gpu_model.fit(X_train, y_train)
    mean_gpu, std_gpu = gpu_model.predict(X_test, return_std=True)
    end_gpu = time.time()
    
    gpu_time = end_gpu - start_gpu
    print(f"Tiempo GPU: {gpu_time:.2f}s")
    
    del gpu_model
    cp.get_default_memory_pool().free_all_blocks()
    
    print("\n--- Ejecutando en CPU ---")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF
    
    cpu_kernel = RBF(length_scale=1.0)
    cpu_model = GaussianProcessRegressor(kernel=cpu_kernel, alpha=1e-5)
    
    start_cpu = time.time()
    cpu_model.fit(X_train, y_train)
    mean_cpu, std_cpu = cpu_model.predict(X_test, return_std=True)
    end_cpu = time.time()
    
    cpu_time = end_cpu - start_cpu
    print(f"Tiempo CPU: {cpu_time:.2f}s")
    
    speedup = cpu_time / gpu_time
    print(f"\n=== RESULTADOS ===")
    print(f"Speedup GPU vs CPU: {speedup:.2f}x")
    print(f"Diferencia en predicciones: {np.max(np.abs(mean_gpu - mean_cpu)):.6f}")


class SparseGPU_GPR:
    """GPR Sparse en GPU para datasets grandes"""
    def __init__(self, kernel, n_inducing=500, noise_level=1e-5):
        self.kernel = kernel
        self.n_inducing = n_inducing
        self.noise_level = noise_level
        self.inducing_points = None
        
    def fit(self, X, y):
        n = X.shape[0]
        indices = np.random.choice(n, self.n_inducing, replace=False)
        self.inducing_points = cp.asarray(X[indices], dtype=cp.float64)
        
        X_gpu = cp.asarray(X, dtype=cp.float64)
        y_gpu = cp.asarray(y, dtype=cp.float64).reshape(-1, 1)
        
        K_mm = self.kernel_matrix_gpu(self.inducing_points, self.inducing_points)
        K_nm = self.kernel_matrix_gpu(X_gpu, self.inducing_points)
        
        sigma = cp.eye(self.n_inducing) * self.noise_level
        A = K_mm + K_nm.T @ K_nm / self.noise_level
        B = K_nm.T @ y_gpu / self.noise_level
        
        self.alpha_sparse = cp.linalg.solve(A, B)
        
    def predict(self, X_test):
        X_test_gpu = cp.asarray(X_test, dtype=cp.float64)
        K_sm = self.kernel_matrix_gpu(X_test_gpu, self.inducing_points)
        return cp.asnumpy(K_sm @ self.alpha_sparse).flatten()


def ejemplo_gpu_gpr():
    """Ejemplo práctico de uso"""
    print("=== EJEMPLO GPU GPR ===")
    
    n_samples = 1000
    X = np.linspace(0, 10, n_samples).reshape(-1, 1)
    y = np.sin(X).flatten() + 0.1 * np.random.randn(n_samples)
    
    kernel = RBFKernelGPU(length_scale=1.0, variance=1.0)
    gpr_gpu = GPU_GaussianProcessRegressor(kernel=kernel, noise_level=0.1)
    
    gpr_gpu.fit(X, y)
    
    X_test = np.linspace(0, 10, 200).reshape(-1, 1)
    mean, std = gpr_gpu.predict(X_test, return_std=True)
    
    print(f"Predicciones completadas: {len(mean)} puntos")
    print(f"Media: {mean[:5]}...")
    print(f"Std: {std[:5]}...")
    
    del gpr_gpu
    cp.get_default_memory_pool().free_all_blocks()

if __name__ == "__main__":
    print(f"Dispositivos CUDA disponibles: {cp.cuda.runtime.getDeviceCount()}")
    
    ejemplo_gpu_gpr()
    

# Решение волнового уравнения в параллелепипеде средствами OpenMP, MPI, CUDA

## Постановка

В параллелепипеде $\Omega=[0,L_x]\times[0,L_y]\times[0,L_z]$ решается начально-краевая задача для волнового уравнения с граничными условиями первого рода.

$$
\begin{cases}
u_{tt}=\Delta u, & (x,y,z)\in\Omega,\quad 0<t\le T, \\
u(x,y,z,0)=\varphi(x,y,z), & u_t(x,y,z,0)=0, \\
u=0, & (x,y,z)\in\partial\Omega.
\end{cases}
$$

Для проверки численного решения используется аналитическое решение

$$
\begin{aligned}
u(x,y,z,t)&=\varphi(x,y,z)\cos(\omega t), \\
\varphi(x,y,z)&=\sin\frac{\pi x}{L_x}\,\sin\frac{\pi y}{L_y}\,\sin\frac{\pi z}{L_z}, \\
\omega&=\pi\sqrt{L_x^{-2}+L_y^{-2}+L_z^{-2}}.
\end{aligned}
$$

## Численный метод

Каждая сторона области делится на $N$ равных отрезков. Шаг по времени выбирается с запасом по условию Куранта.

$$
h_x=\frac{L_x}{N},\quad h_y=\frac{L_y}{N},\quad h_z=\frac{L_z}{N},\qquad
\tau=\frac{1}{2\sqrt{h_x^{-2}+h_y^{-2}+h_z^{-2}}},\quad T=K\tau.
$$

Во внутренних узлах применяется явная разностная схема с семиточечным оператором Лапласа $\Delta_h$.

$$
\begin{aligned}
u^0_{ijk} &= \varphi(x_i,y_j,z_k), \\
u^1_{ijk} &= u^0_{ijk}+\frac{\tau^2}{2}(\Delta_h u^0)_{ijk}, \\
u^{n+1}_{ijk} &= 2u^n_{ijk}-u^{n-1}_{ijk}+\tau^2(\Delta_h u^n)_{ijk},\quad 1\le n<K.
\end{aligned}
$$

Схема имеет второй порядок аппроксимации $O(h^2+\tau^2)$, где $h=\max(h_x,h_y,h_z)$. В памяти хранятся три временных слоя.

## Запуск

Аргументы программы — `Lx Ly Lz N K`. Для MPI дополнительно задаётся разбиение области `BX BY BZ`. Число процессов равно `BX × BY × BZ`.

**Последовательная версия**

```bash
make main
./main 1 1 1 128 20
```

**OpenMP**

```bash
make main_omp
OMP_NUM_THREADS=4 ./main_omp 1 1 1 128 20
```

**MPI**

```bash
make main_mpi
mpirun -np 2 ./main_mpi 1 1 1 128 20 2 1 1
```

**MPI + OpenMP**

```bash
make main_mpi_omp
OMP_NUM_THREADS=4 mpirun --bind-to none -np 2 ./main_mpi_omp 1 1 1 128 20 2 1 1
```

**MPI + CUDA**

```bash
make main_mpi_cuda ARCH=sm_60
CUDA_VISIBLE_DEVICES=0,1 mpirun -np 2 ./main_mpi_cuda 1 1 1 128 20 2 1 1
```

## Результаты

Замеры на кластере при $K=20$ и $L_x=L_y=L_z=L$. В верхнем ряду показано время решения, в нижнем — ускорение относительно последовательной версии.

**MPI и MPI + OpenMP**

![Время решения и ускорение MPI и MPI + OpenMP при четырёх нитях на процесс в гибридной версии](images/mpi_openmp.png)

**MPI + CUDA**

![Время решения и ускорение MPI + CUDA на одной и двух видеокартах](images/mpi_cuda.png)

---

README сгенерирован на основе [отчёта о работе](СКиПОД_отчет_НиколаевГ_622.pdf).

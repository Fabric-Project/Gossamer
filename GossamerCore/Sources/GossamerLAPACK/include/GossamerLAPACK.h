#include <stdbool.h>

/// Solves matrix * x = right for a symmetric positive definite matrix, of which it reads the lower half, row by row. Leaves x in `right`, and the Cholesky
/// factor in `matrix`. False if the matrix is not positive definite.
bool gossamerSolveSymmetric(double *_Nonnull matrix, double *_Nonnull right, int count);

/// Replaces a symmetric matrix, of which it reads one half, by its eigenvectors: one per row, that with the smallest eigenvalue first. `values` gets the
/// eigenvalues. False if it finds none.
bool gossamerEigenvectors(double *_Nonnull matrix, double *_Nonnull values, int count);

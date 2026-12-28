// In C because Swift only sees LAPACK's current interface with a flag that packages may not set.
#include "GossamerLAPACK.h"

#include <Accelerate/Accelerate.h>
#include <stdlib.h>

bool gossamerSolveSymmetric(double *matrix, double *right, int count)
{
    // LAPACK counts by columns, so our lower half is its upper one.
    char half = 'U';
    __LAPACK_int size = count, columns = 1, info = 0;
    dposv_(&half, &size, &columns, matrix, &size, right, &size, &info);
    return info == 0;
}

bool gossamerEigenvectors(double *matrix, double *values, int count)
{
    char wanted = 'V', half = 'U';
    __LAPACK_int size = count, info = 0, workSize = -1;
    double best = 0;
    dsyev_(&wanted, &half, &size, matrix, &size, values, &best, &workSize, &info);
    workSize = (__LAPACK_int)best;
    double *work = malloc(sizeof(double) * (size_t)workSize);
    if (!work) { return false; }
    dsyev_(&wanted, &half, &size, matrix, &size, values, work, &workSize, &info);
    free(work);
    return info == 0;
}

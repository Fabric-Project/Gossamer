// In C because Swift only sees LAPACK's current interface with a flag that packages may not set.
#include "GossamerLAPACK.h"

#include <Accelerate/Accelerate.h>

bool gossamerSolveSymmetric(double *matrix, double *right, int count)
{
    // LAPACK counts by columns, so our lower half is its upper one.
    char half = 'U';
    __LAPACK_int size = count, columns = 1, info = 0;
    dposv_(&half, &size, &columns, matrix, &size, right, &size, &info);
    return info == 0;
}

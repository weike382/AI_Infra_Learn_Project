#include "common.cuh"

Result run_v0(Data& d);
Result run_v1(Data& d);
Result run_v2(Data& d);
Result run_v3(Data& d);
Result run_v4(Data& d);
Result run_v5(Data& d);
Result run_v6(Data& d);
Result run_v7(Data& d);
Result run_cub(Data& d);

int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    printf("N=%d, SMs=%d, FP32, reference=%.6f\n", d.n, d.sm, d.ref);
    bool ok = true;
    ok &= run_v0(d).ok;
    ok &= run_v1(d).ok;
    ok &= run_v2(d).ok;
    ok &= run_v3(d).ok;
    ok &= run_v4(d).ok;
    ok &= run_v5(d).ok;
    ok &= run_v6(d).ok;
    ok &= run_v7(d).ok;
    ok &= run_cub(d).ok;
    return ok ? 0 : 1;
}

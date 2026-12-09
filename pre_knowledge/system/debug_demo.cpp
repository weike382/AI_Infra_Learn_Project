#include <iostream>
int sum(const int* a, int n) {
    int result = 0;
    for (int i = 0; i < n; ++i) result += a[i];
    return result;
}
int main() {
    int a[] = {1, 2, 3, 4};
    int result = sum(a, 3); // 逻辑错误：遗漏最后一个元素；用 GDB 定位，改成 4
    std::cout << result << '\n';
    return result == 10 ? 0 : 1;
}

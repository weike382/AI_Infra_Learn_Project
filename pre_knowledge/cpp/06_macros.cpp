#include <cstdio>
#include <cstdlib>
#include <cstring>
#define BAD_SQUARE(x) x*x
#define SQUARE(x) ((x)*(x))
#define CHECK(x) do { \
    int status=(x); \
    if(status!=0){ \
        std::fprintf(stderr,"%s:%d: %s failed (%d)\n",__FILE__,__LINE__,#x,status); \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)
int fake_api(bool success){return success?0:1;}
constexpr int square(int x){return x*x;}
int main(int argc,char** argv){
    std::printf("bad=%d good=%d function=%d\n",BAD_SQUARE(2+3),SQUARE(2+3),square(2+3));
    if(argc>1 && std::strcmp(argv[1],"--fail")==0) CHECK(fake_api(false));
    else CHECK(fake_api(true));
    std::puts("PASS");
    // 不要 SQUARE(i++)：重复求值；函数替代普通计算宏。
}

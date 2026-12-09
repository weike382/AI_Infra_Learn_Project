import cProfile
import pstats

def work():
    return sum(i*i for i in range(100000))
if __name__ == '__main__':
    with cProfile.Profile() as p:
        work()
    pstats.Stats(p).sort_stats('cumulative').print_stats(5)

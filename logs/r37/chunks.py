import math, sys
N = {"opt":16,"optc":16,"rep":16,"repc":16,"mov":16,"movc":16,"cls":17,"clsc":17,"comb":12,"combc":12,"c5":10,"c5c":10}
per = int(sys.argv[1])
for c, n in N.items():
    k = math.ceil(n / per)
    b = [round(i * n / k) for i in range(k + 1)]
    for i in range(k):
        print(c, b[i], b[i + 1])

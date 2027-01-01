// Elige N columnas de quiniela que maximizan la probabilidad de que ALGUNA tenga 12 o más aciertos.
//
// Hay 3^14 = 4.782.969 resultados posibles. Una columna "cubre" los que difieren de ella en 2 signos
// como mucho (393). Algoritmo voraz: en cada paso se añade la columna que más probabilidad nueva cubre.
// La cobertura es una función submodular, así que el resultado garantiza al menos 1-1/e del óptimo.
//
// Entrada (stdin), por boleto: 14 x 3 probabilidades y el resultado real (14 dígitos 0/1/2, o "-").
// Salida: con "-", una línea por columna (signos y cobertura acumulada); con resultado, la cobertura en
// cada hito, el primer nº de columna que llega a 12 aciertos y los aciertos de la primera columna.
// Uso: g++ -O3 -march=native cpp/cobertura.cpp -o cobertura && ./cobertura N < boletos.txt
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
using namespace std;
constexpr int M = 14, S = 4782969, B = 2187;
static int pw3[M + 1];

template <class F> static void ball(int c, const int* d, F f) {
    f(c);
    for (int i = 0; i < M; i++) for (int a = 1; a < 3; a++) {
        int ci = c + (((d[i] + a) % 3) - d[i]) * pw3[i];
        f(ci);
        for (int j = i + 1; j < M; j++) for (int b = 1; b < 3; b++) f(ci + (((d[j] + b) % 3) - d[j]) * pw3[j]);
    }
}
static void digits(int c, int* d) { for (int i = 0; i < M; i++) { d[i] = c % 3; c /= 3; } }

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 100;
    pw3[0] = 1; for (int i = 0; i < M; i++) pw3[i + 1] = pw3[i] * 3;
    vector<double> w(S), gain(S), best(S / B);
    vector<char> cov(S), dirty(S / B);
    double P[M][3]; char res[32];
    while (true) {
        for (auto& r : P) for (double& v : r) if (scanf("%lf", &v) != 1) return 0;
        if (scanf("%31s", res) != 1) return 0;
        w[0] = 1;
        for (int i = 0; i < M; i++) for (int a = 2; a >= 0; a--) for (int k = 0; k < pw3[i]; k++) w[k + a * pw3[i]] = w[k] * P[i][a];
        // ganancia inicial de cada columna = prob. de 12+: convolución por dimensiones (distancia 0, 1 y 2)
        vector<double> g[3]; g[0] = w; g[1].assign(S, 0); g[2].assign(S, 0);
        for (int i = 0; i < M; i++) for (int hi = 0; hi < S; hi += pw3[i + 1]) for (int k = hi; k < hi + pw3[i]; k++) {
            double v[3][3]; for (int q = 0; q < 3; q++) for (int a = 0; a < 3; a++) v[q][a] = g[q][k + a * pw3[i]];
            for (int a = 0; a < 3; a++) for (int q = 0; q < 3; q++)
                g[q][k + a * pw3[i]] = v[q][a] + (q ? v[q - 1][(a + 1) % 3] + v[q - 1][(a + 2) % 3] : 0);
        }
        for (int k = 0; k < S; k++) gain[k] = g[0][k] + g[1][k] + g[2][k];
        fill(cov.begin(), cov.end(), 0); fill(dirty.begin(), dirty.end(), 1);
        int truth[M]; bool live = res[0] == '-';
        if (!live) for (int i = 0; i < M; i++) truth[i] = res[i] - '0';
        double total = 0; int first = -1, h0 = 0; string marks;
        for (int n = 1; n <= N; n++) {
            int bi = 0; 
            for (int b = 0; b < S / B; b++) {
                if (dirty[b]) { best[b] = *max_element(&gain[b * B], &gain[b * B] + B); dirty[b] = 0; }
                if (best[b] > best[bi]) bi = b;
            }
            int c = int(max_element(&gain[bi * B], &gain[bi * B] + B) - &gain[0]), d[M];
            total += gain[c]; digits(c, d);
            if (live) { for (int i = 0; i < M; i++) putchar("1X2"[d[i]]); printf(" %.8f\n", total); }
            else {
                int h = 0; for (int i = 0; i < M; i++) h += d[i] == truth[i];
                if (n == 1) h0 = h;
                if (h >= 12 && first < 0) first = n;
                if (n==1||n==2||n==8||n==32||n==100||n==300||n==1000) { char t[32]; snprintf(t, 32, " %.6f", total); marks += t; }
            }
            ball(c, d, [&](int o) {
                if (cov[o]) return; cov[o] = 1; double x = w[o]; int e[M]; digits(o, e);
                ball(o, e, [&](int q) { gain[q] -= x; dirty[q / B] = 1; });
            });
        }
        if (!live) { printf("%d %d%s\n", first, h0, marks.c_str()); fflush(stdout); }
    }
}

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// se citeste o linie si se extrag preturile in vecotr su se returneaza un bool
// daca se gaseste un pret negativ sau non numeric
bool parsePrices(const string &line, vector<double> &prices) {
  stringstream ss(line);
  string token;
  // se iau token-uri din linie si se convertesc in double
  // token != nr valid -> false
  // token = nr negativ -> false
  while (ss >> token) {
    try {
      size_t pos;
      double val = stod(token, &pos);
      // verif daca tot cuvantul a fost un nr valid si >=0
      if (pos != token.length() || val < 0) {
        return false;
      }
      prices.push_back(val);
    } catch (...) {
      return false; // eroare de conversie
    }
  }
  return true;
}

void runDoubleAuction(const string &filename) {
  cout << "========================================\n";
  cout << "Fisier test: " << filename << "\n";
  cout << "========================================\n";

  ifstream fin(filename);

  string lineBuyers, lineSellers;
  getline(fin, lineBuyers);
  getline(fin, lineSellers);
  fin.close();

  vector<double> B, S;

  // VALIDARI
  //   preturi < 0 sau non numerice
  if (!parsePrices(lineBuyers, B) || !parsePrices(lineSellers, S)) {
    cout << "ERROR: date invalide !!!\n\n";
    return;
  }

  // lista  goala
  if (B.empty() || S.empty()) {
    cout << "Lista de cumparatori/ vanzatori e goala).\n\n";
    return;
  }

  int n = B.size();
  int m = S.size();

  // sortare B si S
  sort(B.begin(), B.end(), greater<double>());
  sort(S.begin(), S.end());

  // afisare sorted order bbook
  cout << "1. Sorted Order Book:\n";
  cout << "   Buyers (B):  ";
  for (double b : B)
    cout << b << " ";
  cout << "\n   Sellers (S): ";
  for (double s : S)
    cout << s << " ";
  cout << "\n\n";

  // match pairs & breakeven index k
  int k = 0;
  while (k < min(n, m) && B[k] >= S[k]) {
    k++;
  }

  // cazul No trade  (cand cel mai mare bid < cel mai mic pret)
  if (k == 0) {
    cout << "2. Rezultat: NO TRADE (k = 0, cel mai mare bid este sub cel mai "
            "mic pret).\n\n";
    return;
  }

  // afisare cele k perechi
  cout << "2. Breakeven index: k = " << k << "\n";
  cout << "   Perechi match (B_i, S_i):\n";
  for (int i = 0; i < k; i++) {
    cout << "   Perechea " << i + 1 << ": Buyer = " << B[i]
         << ", Seller = " << S[i] << "\n";
  }
  cout << "\n";

  // afisare participanti ramasi pe dinafara
  cout << "3. Participanti ramasi pe dinafara (Left out):\n";
  cout << "   Buyers ramasi:  ";
  if (k == n)
    cout << "niciunul";
  for (int i = k; i < n; i++)
    cout << B[i] << " ";

  cout << "\n   Sellers ramasi: ";
  if (k == m)
    cout << "niciunul";
  for (int i = k; i < m; i++)
    cout << S[i] << " ";
  cout << "\n\n";

  // calcul interval de pret [lo, hi]
  //  daca B{k+1} (B[k] in indexare de la 0) sau S_{k+1} (S[k]) nu exista
  //  este lasat pe dinafara din max / min
  double lo = S[k - 1];
  if (k < n) {
    lo = max(lo, B[k]);
  }

  double hi = B[k - 1];
  if (k < m) {
    hi = min(hi, S[k]);
  }

  cout << "4. Equilibrium price interval: [" << lo << ", " << hi << "]\n\n";
}

int main() {
  cout << "numele fisierului:  ";
  string input;
  cin >> input;

  if (input == "all") {
    vector<string> tests = {"test1_example.txt",       "test2_no_trade.txt",
                            "test3_all_trade.txt",     "test4_diff_counts.txt",
                            "test5_equal_bid_ask.txt", "test6_empty.txt",
                            "test7_invalid.txt"};
    for (const string &t : tests) {
      runDoubleAuction(t);
    }
  } else {
    runDoubleAuction(input);
  }

  return 0;
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace
{

constexpr double kEps = 1e-12;
constexpr double kMinRating = 1.0;
constexpr double kMaxRating = 5.0;
constexpr size_t kMaxAutoPrintUsers = 25;
constexpr size_t kMaxAutoPrintItems = 15;
constexpr size_t kMaxAutoPrintRatedNeighbours = 20;
constexpr size_t kMaxReportedErrors = 50;

struct RatedEntry
{
    int item = -1;
    double rating = 0.0;
};

struct CenteredEntry
{
    int item = -1;
    double value = 0.0;
};

struct RatingDataset
{
    vector<string> users;
    vector<string> items;
    unordered_map<string, int> userIndex;
    unordered_map<string, int> itemIndex;
    vector<vector<RatedEntry>> userRatings; // sorted by item ascending
    long long totalRatings = 0;
};

struct OfflineModel
{
    vector<double> userMean;
    vector<bool> hasUserMean;
    vector<double> itemMean;
    vector<int> itemRatingCount;
    vector<double> itemNorm;
    vector<bool> isZeroCentered;
    vector<double> sim; // flattened n x n symmetric similarity matrix
    double globalMean = 0.0;
    long long totalRatings = 0;
    size_t nItems = 0;

    double similarity(int i, int j) const
    {
        return sim[static_cast<size_t>(i) * nItems + static_cast<size_t>(j)];
    }
};

struct NeighbourInfo
{
    int item = -1;
    double similarity = 0.0;
    double userRating = 0.0;
    bool used = false;
};

enum class PredictionStatus
{
    Predicted,
    AlreadyRated,
    FallbackUserMean,
    FallbackItemMean,
    FallbackGlobalMean,
    NoData
};

struct PredictionResult
{
    PredictionStatus status = PredictionStatus::NoData;
    double predictedRating = 0.0;
    double actualRating = 0.0;
    bool unknownUser = false;
    bool coldStartUser = false;
    bool unknownItem = false;
    bool coldStartItem = false;
    bool zeroCenteredItem = false;
    bool fewerThanK = false;
    int positiveNeighbourCount = 0;
    int usedNeighbourCount = 0;
    int totalUserRatedItems = 0;
    vector<NeighbourInfo> allRatedNeighbours; // sorted by similarity desc
    vector<NeighbourInfo> usedNeighbours;     // top K positive neighbours
};

struct Recommendation
{
    int item = -1;
    double predictedRating = 0.0;
    PredictionStatus status = PredictionStatus::NoData;
    int usedNeighbours = 0;
};

string_view trimView(string_view s)
{
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n'))
    {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n'))
    {
        --end;
    }
    return s.substr(start, end - start);
}

// Split a CSV line into fields, preserving trailing empty fields (e.g. "a,b," -> 3 fields).
// Supports basic RFC-4180 double-quoted fields as well as unquoted fields.
bool splitCsvLine(const string& line, vector<string>& fields)
{
    fields.clear();
    size_t i = 0;
    const size_t n = line.size();

    while (true)
    {
        if (i < n && line[i] == '"')
        {
            ++i;
            string cell;
            bool closed = false;
            while (i < n)
            {
                if (line[i] == '"')
                {
                    if (i + 1 < n && line[i + 1] == '"')
                    {
                        cell.push_back('"');
                        i += 2;
                    }
                    else
                    {
                        ++i;
                        closed = true;
                        break;
                    }
                }
                else
                {
                    cell.push_back(line[i++]);
                }
            }
            if (!closed)
            {
                return false;
            }
            while (i < n && (line[i] == ' ' || line[i] == '\t'))
            {
                ++i;
            }
            fields.push_back(move(cell));
            if (i == n)
            {
                break;
            }
            if (line[i] != ',')
            {
                return false;
            }
            ++i;
        }
        else
        {
            size_t comma = line.find(',', i);
            if (comma == string::npos)
            {
                fields.emplace_back(trimView(string_view(line).substr(i)));
                break;
            }
            fields.emplace_back(trimView(string_view(line).substr(i, comma - i)));
            i = comma + 1;
        }
    }
    return true;
}

bool parseStrictDouble(string_view sv, double& out)
{
    sv = trimView(sv);
    if (sv.empty())
    {
        return false;
    }
    // Reject hex floats or leading/trailing non-numeric tokens cleanly.
    if (sv.size() >= 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X'))
    {
        return false;
    }
    string buf(sv);
    char* endPtr = nullptr;
    out = strtod(buf.c_str(), &endPtr);
    if (endPtr != buf.c_str() + buf.size())
    {
        return false;
    }
    return isfinite(out);
}

bool parsePositiveInt(const string& text, int& out)
{
    string_view sv = trimView(text);
    if (sv.empty())
    {
        return false;
    }
    long long val = 0;
    for (char c : sv)
    {
        if (c < '0' || c > '9')
        {
            return false;
        }
        val = val * 10 + (c - '0');
        if (val > numeric_limits<int>::max())
        {
            return false;
        }
    }
    if (val <= 0)
    {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

double cleanZero(double x)
{
    return (fabs(x) < kEps) ? 0.0 : x;
}

// Fast streaming CSV parser & validator.
// Collects all format/value errors across the file before failing so every bad cell is reported.
bool loadCsv(const string& path, RatingDataset& data, ostream& errOut)
{
    ifstream fin(path, ios::binary);
    if (!fin)
    {
        errOut << "Error: cannot open CSV file '" << path << "'.\n";
        return false;
    }

    string line;
    size_t lineNumber = 0;
    bool foundHeader = false;
    vector<string> headerFields;

    while (getline(fin, line))
    {
        ++lineNumber;
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        // Strip UTF-8 BOM on the first line if present.
        if (lineNumber == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF)
        {
            line.erase(0, 3);
        }
        if (trimView(line).empty())
        {
            continue;
        }
        if (!splitCsvLine(line, headerFields))
        {
            errOut << "Error (line " << lineNumber << "): malformed CSV header.\n";
            return false;
        }
        foundHeader = true;
        break;
    }

    if (!foundHeader)
    {
        errOut << "Error: CSV file '" << path << "' is empty.\n";
        return false;
    }

    if (headerFields.size() < 2)
    {
        errOut << "Error (line " << lineNumber
               << "): header must have a user column and at least one item column.\n";
        return false;
    }

    const size_t expectedCols = headerFields.size();
    const size_t nItems = expectedCols - 1;
    data.items.reserve(nItems);
    data.itemIndex.reserve(nItems * 2);

    size_t errorCount = 0;
    auto recordError = [&](const string& msg) {
        if (errorCount < kMaxReportedErrors)
        {
            errOut << "Error: " << msg << '\n';
        }
        ++errorCount;
    };

    for (size_t j = 1; j < expectedCols; ++j)
    {
        string itemName(trimView(headerFields[j]));
        if (itemName.empty())
        {
            recordError("line " + to_string(lineNumber) + ", column " + to_string(j + 1) +
                        ": empty item name in header.");
            continue;
        }
        auto [it, inserted] = data.itemIndex.emplace(itemName, static_cast<int>(data.items.size()));
        if (!inserted)
        {
            recordError("line " + to_string(lineNumber) + ": duplicate item name '" + itemName + "'.");
            continue;
        }
        data.items.push_back(move(itemName));
    }

    if (errorCount > 0)
    {
        return false;
    }

    // Fast path for unquoted data rows (zero per-cell heap allocations for empty cells).
    vector<string> quotedFields;
    while (getline(fin, line))
    {
        ++lineNumber;
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        if (trimView(line).empty())
        {
            continue;
        }

        const bool hasQuotes = (line.find('"') != string::npos);
        vector<RatedEntry> rowRatings;
        string userName;
        size_t colCount = 0;

        auto validateRatingCell = [&](string_view cell, size_t itemColIdx) {
            cell = trimView(cell);
            if (cell.empty())
            {
                return;
            }
            double val = 0.0;
            if (!parseStrictDouble(cell, val))
            {
                recordError("line " + to_string(lineNumber) + " (user '" + userName + "', item '" +
                            data.items[itemColIdx] + "'): non-numeric rating '" + string(cell) + "'.");
                return;
            }
            if (val < kMinRating || val > kMaxRating)
            {
                ostringstream oss;
                oss << "line " << lineNumber << " (user '" << userName << "', item '"
                    << data.items[itemColIdx] << "'): rating " << cell
                    << " is outside valid range [" << kMinRating << ".." << kMaxRating << "].";
                recordError(oss.str());
                return;
            }
            rowRatings.push_back({static_cast<int>(itemColIdx), val});
        };

        if (hasQuotes)
        {
            if (!splitCsvLine(line, quotedFields))
            {
                recordError("line " + to_string(lineNumber) + ": malformed quoted CSV row.");
                continue;
            }
            colCount = quotedFields.size();
            userName = string(trimView(quotedFields[0]));
            if (userName.empty())
            {
                recordError("line " + to_string(lineNumber) + ": empty user name.");
            }
            if (colCount != expectedCols)
            {
                recordError("line " + to_string(lineNumber) + " (user '" + userName + "'): expected " +
                            to_string(expectedCols) + " columns, found " + to_string(colCount) + ".");
            }
            const size_t limit = min(colCount, expectedCols);
            for (size_t c = 1; c < limit; ++c)
            {
                validateRatingCell(quotedFields[c], c - 1);
            }
        }
        else
        {
            const string_view sv(line);
            size_t pos = 0;
            size_t comma = sv.find(',', pos);
            if (comma == string_view::npos)
            {
                userName = string(trimView(sv));
                colCount = 1;
            }
            else
            {
                userName = string(trimView(sv.substr(0, comma)));
                colCount = 1;
                pos = comma + 1;
                size_t itemColIdx = 0;
                while (true)
                {
                    ++colCount;
                    size_t nextComma = sv.find(',', pos);
                    string_view cell = (nextComma == string_view::npos)
                                           ? sv.substr(pos)
                                           : sv.substr(pos, nextComma - pos);
                    if (itemColIdx < nItems)
                    {
                        validateRatingCell(cell, itemColIdx);
                    }
                    ++itemColIdx;
                    if (nextComma == string_view::npos)
                    {
                        break;
                    }
                    pos = nextComma + 1;
                }
            }

            if (userName.empty())
            {
                recordError("line " + to_string(lineNumber) + ": empty user name.");
            }
            if (colCount != expectedCols)
            {
                recordError("line " + to_string(lineNumber) + " (user '" + userName + "'): expected " +
                            to_string(expectedCols) + " columns, found " + to_string(colCount) + ".");
            }
        }

        if (!userName.empty())
        {
            auto [it, inserted] = data.userIndex.emplace(userName, static_cast<int>(data.users.size()));
            if (!inserted)
            {
                recordError("line " + to_string(lineNumber) + ": duplicate user name '" + userName + "'.");
            }
            else
            {
                data.totalRatings += static_cast<long long>(rowRatings.size());
                data.users.push_back(move(userName));
                data.userRatings.push_back(move(rowRatings));
            }
        }
    }

    if (fin.bad())
    {
        errOut << "Error: I/O failure while reading '" << path << "'.\n";
        return false;
    }

    if (errorCount > 0)
    {
        if (errorCount > kMaxReportedErrors)
        {
            errOut << "... and " << (errorCount - kMaxReportedErrors) << " more error(s).\n";
        }
        errOut << "Aborting due to " << errorCount << " validation error(s) in '" << path << "'.\n";
        return false;
    }

    if (data.users.empty())
    {
        errOut << "Error: CSV file '" << path << "' contains header only (no user rows).\n";
        return false;
    }

    return true;
}

// ============================================================================
// OFFLINE PHASE: user means, centering, and n x n adjusted-cosine similarity S
// Sparse user-row outer-product accumulation: exact math, O(sum_u d_u^2 + n^2).
// ============================================================================
OfflineModel buildOfflineModel(const RatingDataset& data)
{
    const size_t m = data.users.size();
    const size_t n = data.items.size();

    OfflineModel model;
    model.nItems = n;
    model.userMean.assign(m, 0.0);
    model.hasUserMean.assign(m, false);
    model.itemMean.assign(n, 0.0);
    model.itemRatingCount.assign(n, 0);
    model.itemNorm.assign(n, 0.0);
    model.isZeroCentered.assign(n, true);
    model.sim.assign(n * n, 0.0);

    vector<double> itemSum(n, 0.0);
    vector<double> normSq(n, 0.0);
    double globalSum = 0.0;
    long long globalCount = 0;

    vector<CenteredEntry> centeredRow;
    centeredRow.reserve(min<size_t>(n, 256));

    for (size_t u = 0; u < m; ++u)
    {
        const auto& row = data.userRatings[u];
        if (row.empty())
        {
            continue;
        }

        double sum = 0.0;
        for (const RatedEntry& e : row)
        {
            sum += e.rating;
            itemSum[static_cast<size_t>(e.item)] += e.rating;
            ++model.itemRatingCount[static_cast<size_t>(e.item)];
        }
        globalSum += sum;
        globalCount += static_cast<long long>(row.size());

        const double mean = sum / static_cast<double>(row.size());
        model.userMean[u] = mean;
        model.hasUserMean[u] = true;

        centeredRow.clear();
        for (const RatedEntry& e : row)
        {
            const double c = e.rating - mean;
            if (fabs(c) > kEps)
            {
                centeredRow.push_back({e.item, c});
                normSq[static_cast<size_t>(e.item)] += c * c;
            }
        }

        // Accumulate upper-triangular dot products for all pairs (i < j) co-rated by user u.
        // Because row is ordered by item index ascending, centeredRow is also sorted by item ascending.
        const size_t k = centeredRow.size();
        for (size_t a = 0; a < k; ++a)
        {
            const size_t i = static_cast<size_t>(centeredRow[a].item);
            const double vi = centeredRow[a].value;
            double* simRowI = &model.sim[i * n];
            for (size_t b = a + 1; b < k; ++b)
            {
                const size_t j = static_cast<size_t>(centeredRow[b].item);
                simRowI[j] += vi * centeredRow[b].value;
            }
        }
    }

    model.totalRatings = globalCount;
    model.globalMean = (globalCount > 0) ? (globalSum / static_cast<double>(globalCount)) : 0.0;

    for (size_t i = 0; i < n; ++i)
    {
        if (model.itemRatingCount[i] > 0)
        {
            model.itemMean[i] = itemSum[i] / static_cast<double>(model.itemRatingCount[i]);
        }
        model.itemNorm[i] = sqrt(normSq[i]);
        model.isZeroCentered[i] = (model.itemNorm[i] <= kEps);
    }

    for (size_t i = 0; i < n; ++i)
    {
        model.sim[i * n + i] = model.isZeroCentered[i] ? 0.0 : 1.0;
        for (size_t j = i + 1; j < n; ++j)
        {
            double s = 0.0;
            if (!model.isZeroCentered[i] && !model.isZeroCentered[j])
            {
                s = model.sim[i * n + j] / (model.itemNorm[i] * model.itemNorm[j]);
                s = clamp(s, -1.0, 1.0);
                s = cleanZero(s);
            }
            model.sim[i * n + j] = s;
            model.sim[j * n + i] = s;
        }
    }

    return model;
}

// ============================================================================
// ONLINE PHASE: predict r_hat(u_c, i_c) reading ONLY row i_c of S.
// ============================================================================
PredictionResult predictOnlineByIndex(const RatingDataset& data,
                                      const OfflineModel& model,
                                      int uIdx,
                                      int iIdx,
                                      int K,
                                      bool collectAllRatedNeighbours)
{
    PredictionResult res;
    res.unknownUser = (uIdx < 0);
    res.unknownItem = (iIdx < 0);

    const bool userHasRatings = (uIdx >= 0 && !data.userRatings[static_cast<size_t>(uIdx)].empty());
    res.coldStartUser = !userHasRatings;

    const bool itemHasRatings = (iIdx >= 0 && model.itemRatingCount[static_cast<size_t>(iIdx)] > 0);
    res.coldStartItem = !itemHasRatings;

    if (iIdx >= 0 && itemHasRatings && model.isZeroCentered[static_cast<size_t>(iIdx)])
    {
        res.zeroCenteredItem = true;
    }

    // Special case 1: u_c already rated i_c.
    if (uIdx >= 0 && iIdx >= 0)
    {
        const auto& row = data.userRatings[static_cast<size_t>(uIdx)];
        res.totalUserRatedItems = static_cast<int>(row.size());
        auto it = lower_bound(row.begin(), row.end(), iIdx,
                              [](const RatedEntry& e, int target) { return e.item < target; });
        if (it != row.end() && it->item == iIdx)
        {
            res.status = PredictionStatus::AlreadyRated;
            res.actualRating = it->rating;
            res.predictedRating = it->rating;
            return res;
        }
    }

    // Special case 2: cold-start user (unknown user or user with no ratings).
    if (res.coldStartUser)
    {
        if (itemHasRatings)
        {
            res.status = PredictionStatus::FallbackItemMean;
            res.predictedRating = model.itemMean[static_cast<size_t>(iIdx)];
        }
        else if (model.totalRatings > 0)
        {
            res.status = PredictionStatus::FallbackGlobalMean;
            res.predictedRating = model.globalMean;
        }
        else
        {
            res.status = PredictionStatus::NoData;
        }
        return res;
    }

    // Special case 3: cold-start item or item with zero centered vector (norm == 0).
    if (res.coldStartItem || res.zeroCenteredItem)
    {
        if (collectAllRatedNeighbours && iIdx >= 0)
        {
            const auto& row = data.userRatings[static_cast<size_t>(uIdx)];
            res.allRatedNeighbours.reserve(row.size());
            for (const RatedEntry& e : row)
            {
                res.allRatedNeighbours.push_back({e.item, 0.0, e.rating, false});
            }
        }
        res.status = PredictionStatus::FallbackUserMean;
        res.predictedRating = model.userMean[static_cast<size_t>(uIdx)];
        return res;
    }

    // Standard online lookup: read ONLY row iIdx of similarity matrix S.
    const double* simRow = &model.sim[static_cast<size_t>(iIdx) * model.nItems];
    const auto& userRow = data.userRatings[static_cast<size_t>(uIdx)];

    vector<NeighbourInfo> positive;
    positive.reserve(userRow.size());
    if (collectAllRatedNeighbours)
    {
        res.allRatedNeighbours.reserve(userRow.size());
    }

    for (const RatedEntry& e : userRow)
    {
        if (e.item == iIdx)
        {
            continue;
        }
        const double s = simRow[static_cast<size_t>(e.item)];
        if (s > kEps)
        {
            positive.push_back({e.item, s, e.rating, false});
        }
        if (collectAllRatedNeighbours)
        {
            res.allRatedNeighbours.push_back({e.item, s, e.rating, false});
        }
    }

    auto cmpDesc = [](const NeighbourInfo& a, const NeighbourInfo& b) {
        if (fabs(a.similarity - b.similarity) > kEps)
        {
            return a.similarity > b.similarity;
        }
        return a.item < b.item;
    };

    res.positiveNeighbourCount = static_cast<int>(positive.size());

    if (collectAllRatedNeighbours)
    {
        sort(res.allRatedNeighbours.begin(), res.allRatedNeighbours.end(), cmpDesc);
    }

    // Special case 4: no positive neighbours -> fall back to user mean.
    if (positive.empty())
    {
        res.status = PredictionStatus::FallbackUserMean;
        res.predictedRating = model.userMean[static_cast<size_t>(uIdx)];
        return res;
    }

    const int take = min(K, static_cast<int>(positive.size()));
    res.fewerThanK = (take < K);
    res.usedNeighbourCount = take;

    // Partial sort for O(d log K) selection of the K largest positive similarities.
    partial_sort(positive.begin(), positive.begin() + take, positive.end(), cmpDesc);

    double numerator = 0.0;
    double denominator = 0.0;
    unordered_set<int> usedItems;
    if (collectAllRatedNeighbours)
    {
        usedItems.reserve(static_cast<size_t>(take) * 2);
    }

    res.usedNeighbours.reserve(static_cast<size_t>(take));
    for (int idx = 0; idx < take; ++idx)
    {
        positive[static_cast<size_t>(idx)].used = true;
        const auto& nb = positive[static_cast<size_t>(idx)];
        numerator += nb.similarity * nb.userRating;
        denominator += fabs(nb.similarity);
        res.usedNeighbours.push_back(nb);
        if (collectAllRatedNeighbours)
        {
            usedItems.insert(nb.item);
        }
    }

    if (collectAllRatedNeighbours)
    {
        for (auto& nb : res.allRatedNeighbours)
        {
            if (usedItems.count(nb.item) > 0)
            {
                nb.used = true;
            }
        }
    }

    res.status = PredictionStatus::Predicted;
    res.predictedRating = numerator / denominator;
    return res;
}

vector<Recommendation> computeTopRecommendations(const RatingDataset& data,
                                                 const OfflineModel& model,
                                                 int uIdx,
                                                 int K,
                                                 size_t topN)
{
    const size_t n = data.items.size();
    vector<bool> rated(n, false);
    if (uIdx >= 0)
    {
        for (const RatedEntry& e : data.userRatings[static_cast<size_t>(uIdx)])
        {
            rated[static_cast<size_t>(e.item)] = true;
        }
    }

    vector<Recommendation> recs;
    recs.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        if (rated[i])
        {
            continue;
        }
        PredictionResult pred =
            predictOnlineByIndex(data, model, uIdx, static_cast<int>(i), K, false);
        if (pred.status == PredictionStatus::NoData)
        {
            continue;
        }
        recs.push_back({static_cast<int>(i), pred.predictedRating, pred.status,
                        pred.usedNeighbourCount});
    }

    sort(recs.begin(), recs.end(), [&](const Recommendation& a, const Recommendation& b) {
        if (fabs(a.predictedRating - b.predictedRating) > kEps)
        {
            return a.predictedRating > b.predictedRating;
        }
        const bool aCF = (a.status == PredictionStatus::Predicted);
        const bool bCF = (b.status == PredictionStatus::Predicted);
        if (aCF != bCF)
        {
            return aCF > bCF;
        }
        if (a.usedNeighbours != b.usedNeighbours)
        {
            return a.usedNeighbours > b.usedNeighbours;
        }
        return data.items[static_cast<size_t>(a.item)] < data.items[static_cast<size_t>(b.item)];
    });

    if (recs.size() > topN)
    {
        recs.resize(topN);
    }
    return recs;
}

string statusLabel(PredictionStatus status, int usedNeighbours)
{
    switch (status)
    {
    case PredictionStatus::Predicted:
        return "CF (" + to_string(usedNeighbours) + " positive neighbour" +
               (usedNeighbours == 1 ? "" : "s") + ")";
    case PredictionStatus::AlreadyRated:
        return "already rated";
    case PredictionStatus::FallbackUserMean:
        return "fallback: user mean";
    case PredictionStatus::FallbackItemMean:
        return "fallback: item mean";
    case PredictionStatus::FallbackGlobalMean:
        return "fallback: global mean";
    case PredictionStatus::NoData:
        return "no data";
    }
    return "";
}

void printUserMeans(const RatingDataset& data,
                    const OfflineModel& model,
                    int uIdx,
                    const string& userName,
                    bool forceFull)
{
    cout << "=== User Means (r_bar_u) ===\n";
    const size_t m = data.users.size();
    cout << fixed << setprecision(2);

    if (forceFull || m <= kMaxAutoPrintUsers)
    {
        size_t maxNameLen = 4;
        for (const string& u : data.users)
        {
            maxNameLen = max(maxNameLen, u.size());
        }
        for (size_t u = 0; u < m; ++u)
        {
            cout << "  " << left << setw(static_cast<int>(maxNameLen) + 2) << data.users[u];
            if (model.hasUserMean[u])
            {
                cout << right << setw(6) << model.userMean[u] << "  ("
                     << data.userRatings[u].size() << " rating"
                     << (data.userRatings[u].size() == 1 ? "" : "s") << ")";
            }
            else
            {
                cout << "   N/A  (0 ratings - cold start)";
            }
            if (static_cast<int>(u) == uIdx)
            {
                cout << "  <-- current user";
            }
            cout << '\n';
        }
    }
    else
    {
        cout << "  (" << m << " users; omitted for readability - pass --full to print all)\n";
        cout << "  Current user '" << userName << "': ";
        if (uIdx >= 0 && model.hasUserMean[static_cast<size_t>(uIdx)])
        {
            cout << model.userMean[static_cast<size_t>(uIdx)] << " ("
                 << data.userRatings[static_cast<size_t>(uIdx)].size() << " ratings)\n";
        }
        else
        {
            cout << "N/A (cold-start user, 0 ratings)\n";
        }
    }
    cout << '\n';
}

void printSimilarityMatrix(const RatingDataset& data,
                           const OfflineModel& model,
                           int iIdx,
                           bool forceFull)
{
    cout << "=== Item-Item Similarity Matrix S (Adjusted Cosine) ===\n";
    const size_t n = data.items.size();
    cout << fixed << setprecision(2);

    if (forceFull || n <= kMaxAutoPrintItems)
    {
        size_t colWidth = 7;
        for (const string& item : data.items)
        {
            colWidth = max(colWidth, item.size() + 2);
        }

        cout << string(colWidth + 1, ' ');
        for (const string& item : data.items)
        {
            cout << right << setw(static_cast<int>(colWidth)) << item;
        }
        cout << '\n';

        for (size_t i = 0; i < n; ++i)
        {
            cout << left << setw(static_cast<int>(colWidth) + 1) << data.items[i];
            for (size_t j = 0; j < n; ++j)
            {
                cout << right << setw(static_cast<int>(colWidth))
                     << cleanZero(model.similarity(static_cast<int>(i), static_cast<int>(j)));
            }
            if (static_cast<int>(i) == iIdx)
            {
                cout << "  <-- row of i_c";
            }
            if (model.itemRatingCount[i] == 0)
            {
                cout << "  [cold-start item]";
            }
            else if (model.isZeroCentered[i])
            {
                cout << "  [zero centered vector]";
            }
            cout << '\n';
        }
    }
    else
    {
        cout << "  (" << n << " x " << n
             << " similarity matrix computed; omitted for readability - pass --full to print)\n";
        if (iIdx >= 0)
        {
            cout << "  Target item '" << data.items[static_cast<size_t>(iIdx)] << "': "
                 << model.itemRatingCount[static_cast<size_t>(iIdx)] << " ratings, item mean = ";
            if (model.itemRatingCount[static_cast<size_t>(iIdx)] > 0)
            {
                cout << model.itemMean[static_cast<size_t>(iIdx)];
            }
            else
            {
                cout << "N/A";
            }
            cout << ", centered norm = " << model.itemNorm[static_cast<size_t>(iIdx)] << '\n';
        }
    }
    cout << '\n';
}

void printPredictionReport(const RatingDataset& data,
                           const string& userName,
                           const string& itemName,
                           int K,
                           const PredictionResult& pred,
                           bool forceFull)
{
    cout << "=== Online Prediction: r_hat(" << userName << ", " << itemName
         << "), K = " << K << " ===\n";
    cout << fixed << setprecision(2);

    if (pred.status == PredictionStatus::AlreadyRated)
    {
        cout << "  Special case: user '" << userName << "' has ALREADY rated '" << itemName
             << "' (actual rating = " << pred.actualRating << ").\n";
        cout << "  No prediction needed.\n\n";
        return;
    }

    if (pred.unknownUser)
    {
        cout << "  Special case: user '" << userName
             << "' is not in the rating matrix (cold-start user).\n";
    }
    else if (pred.coldStartUser)
    {
        cout << "  Special case: user '" << userName
             << "' has no ratings (cold-start user).\n";
    }

    if (pred.unknownItem)
    {
        cout << "  Special case: item '" << itemName
             << "' is not in the rating matrix (cold-start item).\n";
    }
    else if (pred.coldStartItem)
    {
        cout << "  Special case: item '" << itemName
             << "' has no ratings (cold-start item; centered vector is 0).\n";
    }
    else if (pred.zeroCenteredItem)
    {
        cout << "  Special case: item '" << itemName
             << "' has a ZERO centered vector (norm = 0; every user who rated it gave their own mean rating).\n";
    }

    // Print neighbours table.
    cout << "  Neighbours of '" << itemName << "' rated by '" << userName << "':\n";
    if (pred.allRatedNeighbours.empty())
    {
        cout << "    (none)\n";
    }
    else
    {
        const bool showAll = forceFull || (pred.allRatedNeighbours.size() <= kMaxAutoPrintRatedNeighbours);
        const auto& rowsToPrint = showAll ? pred.allRatedNeighbours : pred.usedNeighbours;

        if (!showAll)
        {
            cout << "    (showing " << rowsToPrint.size() << " selected positive neighbour(s) out of "
                 << pred.positiveNeighbourCount << " positive / " << pred.allRatedNeighbours.size()
                 << " rated items - pass --full to list all)\n";
        }

        if (rowsToPrint.empty())
        {
            cout << "    (0 positive neighbours among " << pred.allRatedNeighbours.size()
                 << " rated items)\n";
        }
        else
        {
            size_t itemWidth = 6;
            for (const auto& nb : rowsToPrint)
            {
                itemWidth = max(itemWidth, data.items[static_cast<size_t>(nb.item)].size() + 2);
            }
            cout << "    " << left << setw(static_cast<int>(itemWidth)) << "Item"
                 << right << setw(12) << "Similarity"
                 << setw(14) << "User Rating"
                 << "   Used?\n";
            cout << "    " << string(itemWidth + 34, '-') << '\n';

            for (const auto& nb : rowsToPrint)
            {
                cout << "    " << left << setw(static_cast<int>(itemWidth))
                     << data.items[static_cast<size_t>(nb.item)]
                     << right << setw(12) << cleanZero(nb.similarity)
                     << setw(14) << nb.userRating
                     << "   " << (nb.used ? "yes" : "no") << '\n';
            }
        }
    }

    if (pred.status == PredictionStatus::Predicted)
    {
        if (pred.fewerThanK)
        {
            cout << "  Note: only " << pred.usedNeighbourCount
                 << " positive neighbour(s) available (fewer than K = " << K << ").\n";
        }
        if (pred.usedNeighbours.size() <= 10)
        {
            cout << "  Formula: (";
            for (size_t i = 0; i < pred.usedNeighbours.size(); ++i)
            {
                if (i > 0)
                {
                    cout << " + ";
                }
                cout << pred.usedNeighbours[i].similarity << " * " << pred.usedNeighbours[i].userRating;
            }
            cout << ") / (";
            for (size_t i = 0; i < pred.usedNeighbours.size(); ++i)
            {
                if (i > 0)
                {
                    cout << " + ";
                }
                cout << fabs(pred.usedNeighbours[i].similarity);
            }
            cout << ")\n";
        }
        cout << "  Predicted rating r_hat(" << userName << ", " << itemName
             << ") = " << pred.predictedRating << '\n';
    }
    else if (pred.status == PredictionStatus::FallbackUserMean)
    {
        if (!pred.coldStartItem && !pred.zeroCenteredItem)
        {
            cout << "  Special case: no positive neighbours found (N = empty).\n";
        }
        cout << "  Fallback -> user mean r_bar(" << userName << ") = " << pred.predictedRating << '\n';
        cout << "  Predicted rating r_hat(" << userName << ", " << itemName
             << ") = " << pred.predictedRating << '\n';
    }
    else if (pred.status == PredictionStatus::FallbackItemMean)
    {
        cout << "  Fallback -> item mean(" << itemName << ") = " << pred.predictedRating << '\n';
        cout << "  Predicted rating r_hat(" << userName << ", " << itemName
             << ") = " << pred.predictedRating << '\n';
    }
    else if (pred.status == PredictionStatus::FallbackGlobalMean)
    {
        cout << "  Fallback -> global mean = " << pred.predictedRating << '\n';
        cout << "  Predicted rating r_hat(" << userName << ", " << itemName
             << ") = " << pred.predictedRating << '\n';
    }
    else
    {
        cout << "  Cannot predict rating: the rating matrix contains no ratings at all.\n";
    }
    cout << '\n';
}

void printUsage(const char* prog)
{
    cerr << "Usage: " << prog << " <ratings.csv> <user> <item> <K> [--full]\n"
         << "  <ratings.csv>  CSV rating matrix (first column = user, remaining = items, empty = unrated)\n"
         << "  <user>         Current user u_c\n"
         << "  <item>         Current item i_c\n"
         << "  <K>            Positive integer number of neighbours\n"
         << "  --full         Optional: print full user means, similarity matrix S, and all neighbours even for large datasets\n";
}

} // namespace

int main(int argc, char* argv[])
{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    vector<string> positional;
    bool forceFull = false;
    for (int i = 1; i < argc; ++i)
    {
        string arg = argv[i];
        if (arg == "--full")
        {
            forceFull = true;
        }
        else if (arg == "--help" || arg == "-h")
        {
            printUsage(argv[0]);
            return 0;
        }
        else
        {
            positional.push_back(move(arg));
        }
    }

    if (positional.size() != 4)
    {
        printUsage(argv[0]);
        return 1;
    }

    const string& csvPath = positional[0];
    const string& userName = positional[1];
    const string& itemName = positional[2];
    int K = 0;
    if (!parsePositiveInt(positional[3], K))
    {
        cerr << "Error: K must be a positive integer (got '" << positional[3] << "').\n";
        return 1;
    }

    using Clock = chrono::steady_clock;

    const auto tLoadStart = Clock::now();
    RatingDataset data;
    if (!loadCsv(csvPath, data, cerr))
    {
        return 1;
    }
    const auto tLoadEnd = Clock::now();

    // Phase 1: Offline computation (user means, centering, similarity matrix S).
    const auto tOfflineStart = Clock::now();
    OfflineModel model = buildOfflineModel(data);
    const auto tOfflineEnd = Clock::now();

    auto userIt = data.userIndex.find(userName);
    const int uIdx = (userIt != data.userIndex.end()) ? userIt->second : -1;

    auto itemIt = data.itemIndex.find(itemName);
    const int iIdx = (itemIt != data.itemIndex.end()) ? itemIt->second : -1;

    // Phase 2: Online prediction for (u_c, i_c).
    const auto tOnlineStart = Clock::now();
    PredictionResult pred = predictOnlineByIndex(data, model, uIdx, iIdx, K, true);
    const auto tOnlineEnd = Clock::now();

    // Bonus: predict all unrated items for u_c and find top-3 recommendations.
    const auto tRecStart = Clock::now();
    vector<Recommendation> topRecs = computeTopRecommendations(data, model, uIdx, K, 3);
    const auto tRecEnd = Clock::now();

    const double loadMs = chrono::duration<double, milli>(tLoadEnd - tLoadStart).count();
    const double offlineMs = chrono::duration<double, milli>(tOfflineEnd - tOfflineStart).count();
    const double onlineMs = chrono::duration<double, milli>(tOnlineEnd - tOnlineStart).count();
    const double recMs = chrono::duration<double, milli>(tRecEnd - tRecStart).count();

    const double totalCells = static_cast<double>(data.users.size()) * static_cast<double>(data.items.size());
    const double densityPct = (totalCells > 0.0) ? (100.0 * static_cast<double>(data.totalRatings) / totalCells) : 0.0;

    cout << "=== Dataset Summary ===\n";
    cout << "  File:    " << csvPath << '\n';
    cout << "  Shape:   " << data.users.size() << " users x " << data.items.size() << " items\n";
    cout << fixed << setprecision(2);
    cout << "  Ratings: " << data.totalRatings << " (" << densityPct << "% density";
    if (model.totalRatings > 0)
    {
        cout << ", global mean = " << model.globalMean;
    }
    cout << ")\n";
    cout << "  Timings: load = " << loadMs << " ms | offline (build S) = " << offlineMs
         << " ms | online (predict 1 item) = " << setprecision(4) << onlineMs
         << " ms | top-3 scan = " << setprecision(2) << recMs << " ms\n\n";

    printUserMeans(data, model, uIdx, userName, forceFull);
    printSimilarityMatrix(data, model, iIdx, forceFull);
    printPredictionReport(data, userName, itemName, K, pred, forceFull);

    cout << "=== Bonus: Top-3 Recommendations for '" << userName << "' ===\n";
    cout << fixed << setprecision(2);
    if (topRecs.empty())
    {
        if (model.totalRatings == 0)
        {
            cout << "  No recommendations possible (no ratings in dataset).\n";
        }
        else
        {
            cout << "  User '" << userName << "' has already rated all items.\n";
        }
    }
    else
    {
        size_t unratedCount = data.items.size();
        if (uIdx >= 0)
        {
            unratedCount -= data.userRatings[static_cast<size_t>(uIdx)].size();
        }
        cout << "  Unrated items evaluated: " << unratedCount << '\n';
        for (size_t idx = 0; idx < topRecs.size(); ++idx)
        {
            const auto& r = topRecs[idx];
            cout << "  " << (idx + 1) << ". " << data.items[static_cast<size_t>(r.item)]
                 << " -> predicted rating = " << r.predictedRating
                 << "  [" << statusLabel(r.status, r.usedNeighbours) << "]\n";
        }
    }

    return 0;
}

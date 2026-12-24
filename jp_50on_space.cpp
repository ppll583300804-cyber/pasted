// jp_50on_space.cpp
// 日文50音版：空间大小以50为基准留余量（用64）
// g++ -O3 -std=c++17 -march=native jp_50on_space.cpp -o jp_50on_space

#include <bits/stdc++.h>
#include <sys/resource.h>
using namespace std;

using u32 = uint32_t;
using u64 = uint64_t;
using u16 = uint16_t;
using u8  = uint8_t;

static const u32 SLOT_NUM = 0xFFFFFFF1u;
static const u32 SLOT_PAD = 0xFFFFFFF2u;
static const u32 SPACE_SIZE = 64;  // 50 + 余量，用2的幂方便分桶

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 hash_vec(const vector<u32>& v, u64 seed = 0x123456789abcdef0ULL) {
    u64 h = seed ^ (u64)v.size();
    for (u32 x : v) {
        h ^= mix64((u64)x + 0x9e3779b97f4a7c15ULL);
        h = (h << 27) | (h >> (64 - 27));
        h = h * 5 + 0x52dce729ULL;
    }
    return mix64(h);
}

static double peak_mem_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

// 标准50音表（平假名，含浊音/半浊音/拗音常用扩展，约70个，覆盖常用）
static const vector<u32> GOJUON = {
    0x3042,0x3044,0x3046,0x3048,0x304A, // あいうえお
    0x304B,0x304D,0x304F,0x3051,0x3053, // かきくけこ
    0x3055,0x3057,0x3059,0x305B,0x305D, // さしすせそ
    0x305F,0x3061,0x3064,0x3066,0x3068, // たちつてと
    0x306A,0x306B,0x306C,0x306D,0x306E, // なにぬねの
    0x306F,0x3072,0x3075,0x3078,0x307B, // はひふへほ
    0x307E,0x307F,0x3080,0x3081,0x3082, // まみむめも
    0x3084,0x3086,0x3088,             // やゆよ
    0x3089,0x308A,0x308B,0x308C,0x308D, // らりるれろ
    0x308F,0x3092,0x3093,             // わをん
    // 浊音/半浊音常用
    0x304C,0x304E,0x3050,0x3052,0x3054, // がぎぐげご
    0x3056,0x3058,0x305A,0x305C,0x305E, // ざじずぜぞ
    0x3060,0x3062,0x3065,0x3067,0x3069, // だぢづでど
    0x3070,0x3073,0x3076,0x3079,0x307C, // ばびぶべぼ
    0x3071,0x3074,0x3077,0x307A,0x307D  // ぱぴぷぺぽ
};

struct RadialSpace50 {
    vector<u32> rank_to_cp;
    vector<u16> rank_to_ring;
    unordered_map<u32, u32> cp_to_rank;
    u32 next_dynamic = 0;

    static u16 ring_of_rank(u32 rank) {
        if (rank < 8) return 0;          // 中心 8
        if (rank < 8 + 16) return 1;
        if (rank < 8 + 16 + 32) return 2;
        return 3;
    }

    void build_from_freq(const unordered_map<u32, u64>& freq) {
        vector<pair<u64, u32>> items;
        for (auto& kv : freq) items.push_back({kv.second, kv.first});
        sort(items.begin(), items.end(), [](auto& a, auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        for (size_t i = 0; i < items.size(); i++) {
            u32 cp = items[i].second;
            rank_to_cp.push_back(cp);
            rank_to_ring.push_back(ring_of_rank((u32)i));
            cp_to_rank[cp] = (u32)i;
        }
        next_dynamic = (u32)rank_to_cp.size();
    }

    u32 encode(u32 cp) {
        auto it = cp_to_rank.find(cp);
        if (it != cp_to_rank.end()) return it->second;
        u32 rank = next_dynamic++;
        cp_to_rank[cp] = rank;
        rank_to_cp.push_back(cp);
        rank_to_ring.push_back(3);
        return rank;
    }

    // 空间坐标：落在 SPACE_SIZE 格内
    array<u8,2> coord_of_rank(u32 rank) const {
        u32 idx = rank % SPACE_SIZE;
        return {(u8)(idx % 8), (u8)(idx / 8)};
    }
};

struct NormOut {
    vector<u32> toks;
    u64 route_hash = 0;
    u64 payload_hash = 0;
    u64 exact_hash = 0;
};

static inline bool is_digit(u32 c) { return c >= '0' && c <= '9'; }

static NormOut normalize(const string& text, RadialSpace50& cb) {
    // 简单 UTF-8 解码 + 数字槽位
    NormOut out;
    out.toks.reserve(text.size());
    u64 ph = 0x243f6a8885a308d3ULL;
    u32 pidx = 0;
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = text[i];
        u32 cp = 0;
        if (c < 0x80) { cp = c; i++; }
        else if ((c >> 5) == 0x6 && i + 1 < text.size()) {
            cp = ((c & 0x1F) << 6) | (text[i+1] & 0x3F); i += 2;
        } else if ((c >> 4) == 0xE && i + 2 < text.size()) {
            cp = ((c & 0x0F) << 12) | ((text[i+1] & 0x3F) << 6) | (text[i+2] & 0x3F); i += 3;
        } else { cp = c; i++; }

        if (is_digit(cp)) {
            u64 val = 0;
            while (i < text.size() && is_digit(text[i])) {
                val = val * 10 + (text[i] - '0');
                i++;
            }
            out.toks.push_back(SLOT_NUM);
            ph = mix64(ph ^ mix64(val + 0x9e3779b97f4a7c15ULL + pidx));
            pidx++;
        } else if (cp >= 0x3040 && cp <= 0x309F) { // 平假名范围
            out.toks.push_back(cb.encode(cp));
        } else if (cp > ' ') {
            out.toks.push_back(cb.encode(cp));
        }
    }
    out.route_hash = hash_vec(out.toks);
    out.payload_hash = (pidx > 0) ? mix64(ph ^ pidx) : 0;
    out.exact_hash = mix64(out.route_hash ^ mix64(out.payload_hash + 1));
    return out;
}

struct Triple {
    u32 a, b, c;
    bool operator==(const Triple& o) const { return a==o.a && b==o.b && c==o.c; }
};
struct TripleHash {
    size_t operator()(const Triple& t) const {
        u64 h = mix64(((u64)t.a << 32) | t.b);
        h ^= mix64((u64)t.c + 1);
        return (size_t)h;
    }
};

struct LayerStat {
    int layer; string kind; size_t rules; double avg_len; size_t tokens; string stop;
};

struct Folder {
    int max_layers = 10;
    u32 tri_min_freq = 15;
    u32 tri_max_rules = 2000;
    bool use_tri = true;
    bool use_block = true;
    u32 bi_min_freq = 3;
    u32 bi_max_rules = 30000;
    u32 next_tri = 20000000, next_block = 30000000, next_bi = 10000000;
    vector<Triple> tri_rules;
    vector<u64> bi_rules;
    vector<LayerStat> stats;
    vector<vector<u32>> seqs;
    size_t tri_max_bucket = 0;

    size_t tri_bytes() const { return tri_rules.size() * 12ULL; }
    size_t bi_bytes() const { return bi_rules.size() * 8ULL; }
    size_t folded_tokens() const { size_t t=0; for(auto& s:seqs) t+=s.size(); return t; }

    void build(vector<vector<u32>> input) {
        seqs = std::move(input);
        tri_rules.clear(); bi_rules.clear(); stats.clear();
        next_tri=20000000; next_block=30000000; next_bi=10000000; tri_max_bucket=0;

        if (use_tri && tri_min_freq>0) {
            unordered_map<Triple,u32,TripleHash> tcnt;
            for (auto& s:seqs) for(size_t i=0;i+2<s.size();i++) tcnt[Triple{s[i],s[i+1],s[i+2]}]++;
            vector<pair<Triple,u32>> cand;
            for (auto& kv:tcnt) if(kv.second>=tri_min_freq && (double)kv.second*8.0>12.0*1.5) cand.push_back(kv);
            sort(cand.begin(),cand.end(),[](auto& a,auto& b){
                if(a.second!=b.second) return a.second>b.second;
                if(a.first.a!=b.first.a) return a.first.a<b.first.a;
                if(a.first.b!=b.first.b) return a.first.b<b.first.b;
                return a.first.c<b.first.c;
            });
            if(cand.size()>tri_max_rules) cand.resize(tri_max_rules);
            unordered_map<Triple,u32,TripleHash> tmap;
            vector<u32> buckets(4096,0);
            for(size_t k=0;k<cand.size();k++){
                u32 nid=next_tri+(u32)k; tmap[cand[k].first]=nid; tri_rules.push_back(cand[k].first);
                u64 h=mix64(((u64)cand[k].first.a<<32)|cand[k].first.b)^mix64(cand[k].first.c+1);
                buckets[h&4095]++;
            }
            next_tri+=(u32)cand.size()+1000;
            for(u32 c:buckets) tri_max_bucket=max<size_t>(tri_max_bucket,c);
            vector<vector<u32>> ns; ns.reserve(seqs.size());
            for(auto& s:seqs){
                vector<u32> o; o.reserve(s.size()); size_t p=0;
                while(p<s.size()){
                    if(p+2<s.size()){ auto it=tmap.find(Triple{s[p],s[p+1],s[p+2]}); if(it!=tmap.end()){o.push_back(it->second);p+=3;continue;} }
                    o.push_back(s[p]); p++;
                }
                ns.push_back(std::move(o));
            }
            seqs.swap(ns);
            size_t tot=0; for(auto& s:seqs) tot+=s.size();
            stats.push_back({0,"tri",tri_rules.size(),seqs.empty()?0:(double)tot/seqs.size(),tot,""});
        }

        if (use_block) {
            unordered_map<u64,u32> bmap; vector<vector<u32>> ns; ns.reserve(seqs.size()); size_t ub=0;
            auto choose_B=[](size_t len)->int{ if(len<=8)return 1; if(len<=32)return 2; return 4; };
            for(auto& s:seqs){
                int B=choose_B(s.size()); if(B==1){ns.push_back(s);continue;}
                vector<u32> pad=s; while(pad.size()%B) pad.push_back(SLOT_PAD);
                vector<u32> bids;
                for(size_t i=0;i<pad.size();i+=B){
                    u64 k=0; for(int j=0;j<B;j++) k=mix64(k^((u64)pad[i+j]+0x9e3779b97f4a7c15ULL*(j+1)));
                    auto it=bmap.find(k); u32 bid=(it==bmap.end())?(next_block+(u32)ub++):it->second;
                    if(it==bmap.end()) bmap.emplace(k,bid); bids.push_back(bid);
                }
                ns.push_back(std::move(bids));
            }
            seqs.swap(ns);
            size_t tot=0; for(auto& s:seqs) tot+=s.size();
            stats.push_back({0,"block",ub,seqs.empty()?0:(double)tot/seqs.size(),tot,""});
        }

        for(int layer=1;layer<=max_layers;layer++){
            size_t tp=0; for(auto& s:seqs) if(s.size()>=2) tp+=s.size()-1;
            if(tp==0){ size_t tot=0; for(auto& s:seqs) tot+=s.size(); stats.push_back({layer,"bi",0,seqs.empty()?0:(double)tot/seqs.size(),tot,"no_pairs"}); break; }
            vector<u64> pairs; pairs.reserve(tp);
            for(auto& s:seqs) for(size_t i=0;i+1<s.size();i++) pairs.push_back(((u64)s[i]<<32)|s[i+1]);
            sort(pairs.begin(),pairs.end());
            vector<pair<u64,u32>> cand; size_t i=0;
            while(i<pairs.size()){ size_t j=i+1; while(j<pairs.size()&&pairs[j]==pairs[i]) j++; u32 cnt=(u32)(j-i); if(cnt>=bi_min_freq) cand.push_back({pairs[i],cnt}); i=j; }
            pairs.clear(); pairs.shrink_to_fit();
            if(cand.empty()){ size_t tot=0; for(auto& s:seqs) tot+=s.size(); stats.push_back({layer,"bi",0,seqs.empty()?0:(double)tot/seqs.size(),tot,"no_high_freq"}); break; }
            sort(cand.begin(),cand.end(),[](auto& a,auto& b){ if(a.second!=b.second) return a.second>b.second; return a.first<b.first; });
            if(cand.size()>bi_max_rules) cand.resize(bi_max_rules);
            u32 base=next_bi; next_bi+=(u32)cand.size()+1000;
            unordered_map<u64,u32> rmap;
            for(size_t k=0;k<cand.size();k++){ rmap[cand[k].first]=base+(u32)k; bi_rules.push_back(cand[k].first); }
            vector<vector<u32>> ns; ns.reserve(seqs.size());
            for(auto& s:seqs){
                vector<u32> o; o.reserve(s.size()/2+2); size_t p=0;
                while(p<s.size()){
                    if(p+1<s.size()){ u64 pr=((u64)s[p]<<32)|s[p+1]; auto it=rmap.find(pr); if(it!=rmap.end()){o.push_back(it->second);p+=2;continue;} }
                    o.push_back(s[p]); p++;
                }
                ns.push_back(std::move(o));
            }
            seqs.swap(ns);
            size_t tot=0; for(auto& s:seqs) tot+=s.size();
            stats.push_back({layer,"bi",cand.size(),seqs.empty()?0:(double)tot/seqs.size(),tot,""});
        }
    }
};

static string make_jp_string(const vector<u32>& cps) {
    string s; s.reserve(cps.size()*3);
    for(u32 cp:cps){
        if(cp<0x80) s.push_back((char)cp);
        else if(cp<0x800){ s.push_back((char)(0xC0|cp>>6)); s.push_back((char)(0x80|cp&0x3F)); }
        else { s.push_back((char)(0xE0|cp>>12)); s.push_back((char)(0x80|(cp>>6)&0x3F)); s.push_back((char)(0x80|cp&0x3F)); }
    }
    return s;
}

static vector<string> gen_jp_corpus(size_t n, u64 seed=42) {
    vector<vector<u32>> bases;
    // 几个固定短语用50音组合
    bases.push_back({0x3042,0x308A,0x304C,0x3068,0x3046}); // ありがとう
    bases.push_back({0x3053,0x3093,0x306B,0x3061,0x306F}); // こんにちは
    bases.push_back({0x304A,0x306F,0x3088,0x3046,0x3054,0x3056,0x3044,0x307E,0x3059}); // おはようございます
    bases.push_back({0x3059,0x307F,0x307E,0x305B,0x3093}); // すみません
    bases.push_back({0x3069,0x3046,0x3057,0x3066}); // どうして
    bases.push_back({0x306A,0x3093,0x3067,0x3059,0x304B}); // なんですか
    bases.push_back({0x308F,0x304B,0x308A,0x307E,0x3057,0x305F}); // わかりました
    bases.push_back({0x304A,0x306D,0x304C,0x3044,0x3057,0x307E,0x3059}); // お願いします

    vector<string> docs; docs.reserve(n);
    u64 st=seed; auto rng=[&]()->u64{ st^=st<<13; st^=st>>7; st^=st<<17; return st; };
    for(size_t i=0;i<n;i++){
        u64 r=rng()%100; vector<u32> q;
        if(r<40){
            auto& b=bases[rng()%bases.size()]; q=b;
            if(rng()%4==0){ q.push_back(' '); string num=to_string(rng()%1000); for(char c:num) q.push_back(c); }
        } else if(r<70){
            size_t reps=2+rng()%3; auto& b=bases[rng()%bases.size()];
            for(size_t j=0;j<reps;j++) q.insert(q.end(),b.begin(),b.end());
            q.push_back(' '); string num=to_string(rng()%10000); for(char c:num) q.push_back(c);
        } else {
            q.push_back(0x7B2C); q.push_back(rng()%50+1); // 第N
            size_t k=3+rng()%5;
            for(size_t j=0;j<k;j++){ auto& b=bases[rng()%bases.size()]; q.insert(q.end(),b.begin(),b.end()); }
            string num=to_string(rng()%100000); for(char c:num) q.push_back(c);
        }
        docs.push_back(make_jp_string(q));
    }
    return docs;
}

static int check_adv(RadialSpace50& cb) {
    vector<pair<string,string>> pairs={
        {"ありがとう","ありがとうございます"},
        {"こんにちは","こんばんは"},
        {"どうして","なんですか"},
        {"わかりました","お願いします"}
    };
    int conflicts=0;
    for(auto& p:pairs){
        auto A=normalize(p.first,cb); auto B=normalize(p.second,cb);
        if(A.exact_hash==B.exact_hash) conflicts++;
    }
    return conflicts;
}

int main(int argc,char** argv){
    size_t N=200000; int max_layers=10; u64 seed=42;
    for(int i=1;i<argc;i++){
        string a=argv[i]; auto next=[&]()->string{return(i+1<argc)?argv[++i]:"";};
        if(a=="--n") N=stoull(next());
        else if(a=="--max-layers") max_layers=stoi(next());
        else if(a=="--seed") seed=stoull(next());
    }

    cout << "=== 日文50音空间压缩（空间大小=" << SPACE_SIZE << "，以50为基准留余量） ===\n";
    cout << "N=" << N << " max_layers=" << max_layers << "\n";

    auto raw=gen_jp_corpus(N,seed);
    unordered_map<u32,u64> freq;
    for(auto& s:raw){
        size_t i=0;
        while(i<s.size()){
            unsigned char c=s[i]; u32 cp=0;
            if(c<0x80){cp=c;i++;}
            else if((c>>5)==0x6&&i+1<s.size()){cp=((c&0x1F)<<6)|(s[i+1]&0x3F);i+=2;}
            else if((c>>4)==0xE&&i+2<s.size()){cp=((c&0x0F)<<12)|((s[i+1]&0x3F)<<6)|(s[i+2]&0x3F);i+=3;}
            else{cp=c;i++;}
            if(cp>=0x3040&&cp<=0x309F) freq[cp]++;
        }
    }

    RadialSpace50 cb; cb.build_from_freq(freq);
    size_t ring_cnt[4]={0};
    for(size_t i=0;i<cb.rank_to_cp.size();i++) ring_cnt[min<size_t>(cb.rank_to_ring[i],3)]++;
    size_t in_space=0; for(size_t i=0;i<cb.rank_to_cp.size();i++) if(i<SPACE_SIZE) in_space++;
    cout << "[50音空间] 不同假名=" << cb.rank_to_cp.size()
         << " 空间容量=" << SPACE_SIZE << " 落格=" << in_space
         << " 利用率=" << fixed << setprecision(1) << 100.0*in_space/SPACE_SIZE << "%\n";
    cout << " 环分布 R0=" << ring_cnt[0] << " R1=" << ring_cnt[1] << " R2=" << ring_cnt[2] << " R3=" << ring_cnt[3] << "\n";

    vector<NormOut> unique; unordered_set<u64> seen; seen.reserve(N*2+1);
    for(auto& s:raw){ auto no=normalize(s,cb); if(seen.insert(no.exact_hash).second) unique.push_back(std::move(no)); }
    unordered_map<u64,u32> route_map; vector<vector<u32>> templates; size_t template_raw=0;
    for(auto& nd:unique){
        auto it=route_map.find(nd.route_hash);
        if(it==route_map.end()){ route_map.emplace(nd.route_hash,(u32)route_map.size()); template_raw+=nd.toks.size(); templates.push_back(nd.toks); }
    }
    cout << "原始文档=" << raw.size() << " 唯一文档=" << unique.size()
         << " 模板数=" << route_map.size() << " 模板原始token=" << template_raw << "\n";

    struct Cfg{string name; bool tri; u32 tf; bool blk; u32 bf;};
    vector<Cfg> cfgs={
        {"pure_bi",false,0,false,2},
        {"pure_bi_f3",false,0,false,3},
        {"bi+block",false,0,true,3},
        {"tri15+block",true,15,true,3},
        {"tri10+block_f3",true,10,true,3},
    };

    cout << "\n--- 配置对比 ---\n";
    cout << left << setw(18) << "配置"
         << right << setw(10) << "折叠tok"
         << setw(8) << "三元规则"
         << setw(8) << "二元规则"
         << setw(10) << "总字节"
         << setw(8) << "压缩比"
         << setw(6) << "层数"
         << setw(8) << "构建s"
         << setw(8) << "最大桶" << "\n";
    cout << string(100,'-') << "\n";

    for(auto& c:cfgs){
        Folder f; f.max_layers=max_layers; f.use_tri=c.tri; f.tri_min_freq=c.tf; f.use_block=c.blk; f.bi_min_freq=c.bf; f.bi_max_rules=30000;
        auto t0=chrono::steady_clock::now(); f.build(templates); double dt=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
        size_t folded=f.folded_tokens(); size_t tb=folded*4ULL+f.tri_bytes()+f.bi_bytes();
        double ratio=(double)(template_raw*4ULL)/max<size_t>(tb,1);
        int layers=0; for(auto& st:f.stats) layers=max(layers,st.layer);
        cout << left << setw(18) << c.name
             << right << setw(10) << folded
             << setw(8) << f.tri_rules.size()
             << setw(8) << f.bi_rules.size()
             << setw(10) << tb
             << setw(8) << fixed << setprecision(2) << ratio
             << setw(6) << layers
             << setw(8) << setprecision(3) << dt
             << setw(8) << f.tri_max_bucket << "\n";
    }

    {
        Folder f; f.max_layers=max_layers; f.use_tri=true; f.tri_min_freq=15; f.use_block=true; f.bi_min_freq=3;
        f.build(templates);
        cout << "\n[tri15+block 每层明细]\n";
        for(auto& st:f.stats)
            cout << "  L" << st.layer << " (" << st.kind << ") rules=" << st.rules
                 << " avg=" << fixed << setprecision(2) << st.avg_len
                 << " tokens=" << st.tokens << " " << st.stop << "\n";
        cout << "  三元4096桶最大=" << f.tri_max_bucket << "\n";
    }

    cout << "\n[对抗校验] 误合并总数=" << check_adv(cb) << "\n";
    cout << "峰值内存≈" << fixed << setprecision(1) << peak_mem_mb() << "MB\n";
    return 0;
}

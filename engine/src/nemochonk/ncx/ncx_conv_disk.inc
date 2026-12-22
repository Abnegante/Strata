// ncx_conv_disk.inc - disk tier behind the host-RAM conversation cache (--conversation-cache-dir / --conversation-cache-gb).
// Adapted from inkling2/ink_conv_disk.h (same file layout ideas: identity header, token ids, hashed payload, tmp + rename, size cap
// with least-recently-used eviction, earlier turns of the same chat superseded).  A conversation the RAM cache evicts (or one larger
// than the RAM cache) is written here instead of being dropped; a request whose prefix is only on disk reads it back into host memory
// and goes through the normal ncx_park_restore path.  Payload is streamed piece by piece (no second in-RAM copy of a parked
// conversation).  Conversations with pictures are written too: the KV already holds what the pictures contributed, so the file only adds
// the signature (content hash, byte size, token count) of every picture, and a request resumes only when its pictures are the same ones.
// The hash detects accidental damage (64-bit word mix, not cryptographic): restore only files this engine wrote.

static uint64_t ncxd_hash64(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * 0xC2B2AE3D27D4EB4Full);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    }
    uint64_t t = 0;
    for (size_t k = 0; i + k < n; ++k) t |= static_cast<uint64_t>(p[i + k]) << (8 * k);
    h ^= t * 0x165667B19E3779F9ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return h;
}

class NcxConvDisk {
public:
    struct Entry {
        std::filesystem::path path;
        std::vector<int> toks;
        std::vector<uint32_t> ck_lens;   // checkpoint lengths inside toks (each checkpoint covers toks[0, len))
        std::vector<NcxImgSig> imgs;     // pictures of the conversation, in order
        std::vector<uint32_t> ck_imgs;   // how many of them lie inside each checkpoint
        uint64_t bytes = 0, stamp = 0;
    };

    bool open(const std::string& dir, uint64_t cap, const std::string& identity, std::string& err) {
        namespace fs = std::filesystem;
        dir_ = dir; cap_ = cap; identity_ = identity;
        id_hash_ = ncxd_hash64(identity.data(), identity.size(), 0x9E3779B97F4A7C15ull);
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (!fs::is_directory(dir, ec)) { err = "cannot use the folder " + dir; return false; }
        fs::permissions(dir, fs::perms::owner_all, ec);   // the files hold private conversations
        std::vector<std::pair<int64_t, Entry>> found;
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string name = de.path().filename().string();
            if (name.rfind("ncxconv-", 0) != 0) continue;                                   // never touch a file that is not ours
            if (name.size() > 4 && name.substr(name.size() - 4) == ".tmp") { fs::remove(de.path(), ec); continue; }
            Entry e;
            uint64_t plen = 0, phash = 0;
            FILE* f = std::fopen(de.path().string().c_str(), "rb");
            const bool ok = f && read_header(f, e, plen, phash) && fs::file_size(de.path(), ec) == header_bytes(e) + plen;
            if (f) std::fclose(f);
            if (!ok) { fs::remove(de.path(), ec); ++dropped_; continue; }
            e.path = de.path();
            e.bytes = (uint64_t)fs::file_size(de.path(), ec);
            found.emplace_back((int64_t)fs::last_write_time(de.path(), ec).time_since_epoch().count(), std::move(e));
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& fe : found) { fe.second.stamp = ++clock_; entries_.push_back(std::move(fe.second)); }
        make_room(0, fs::path());
        return true;
    }
    size_t count() const { return entries_.size(); }
    size_t dropped() const { return dropped_; }
    uint64_t cap() const { return cap_; }
    uint64_t total_bytes() const { uint64_t t = 0; for (const auto& e : entries_) t += e.bytes; return t; }

    // Is a file with exactly these tokens stored?  A hit counts as a use.
    bool has(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
        for (auto& e : entries_) if (e.toks == toks && same_imgs(e.imgs, imgs, imgs.size()) && e.imgs.size() == imgs.size()) { e.stamp = ++clock_; return true; }
        return false;
    }

    // Best stored checkpoint for a request: the longest checkpoint (shorter than ids) whose tokens are a prefix of ids and whose pictures are
    // the first pictures of the request, longer than min_pc.
    bool find_best(const std::vector<int>& ids, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b, int min_pc, size_t& idx, int& pc) const {
        bool got = false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const size_t l = ncx_lcp(e.toks, ids, e.toks.size());
            for (size_t k = 0; k < e.ck_lens.size(); ++k) {
                const uint32_t c = e.ck_lens[k];
                if (c > l || c >= ids.size() || (int)c <= min_pc || (got && (int)c <= pc)) continue;
                const std::vector<NcxImgSig> ci(e.imgs.begin(), e.imgs.begin() + e.ck_imgs[k]);
                if (!ncx_imgs_prefix_match(ci, req_h, req_b)) continue;
                idx = i; pc = (int)c; got = true;
            }
        }
        return got;
    }

    bool save(const NcxParkedConv& p, std::string& err) {
        namespace fs = std::filesystem;
        for (const auto& im : p.imgs) if (!im.bytes) { err = "a picture without a signature"; return false; }  // 0/0 = unreadable file: would match any other one
        Entry e;
        e.toks = p.toks;
        e.imgs = p.imgs;
        for (const auto& c : p.ckpts) {
            if (!ncx_imgs_match_live(c.imgs, p.imgs)) { err = "a checkpoint with other pictures"; return false; }
            e.ck_lens.push_back((uint32_t)c.toks.size());
            e.ck_imgs.push_back((uint32_t)c.imgs.size());
        }
        // payload pieces (the same split is used by load(): the hash chains over the pieces)
        std::vector<std::vector<uint8_t>> small;
        small.reserve(2 + p.ckpts.size());
        std::vector<std::pair<const void*, size_t>> pieces;
        auto add_small = [&](std::initializer_list<std::pair<const void*, size_t>> fields) {
            small.emplace_back();
            for (const auto& fd : fields) small.back().insert(small.back().end(), (const uint8_t*)fd.first, (const uint8_t*)fd.first + fd.second);
            pieces.emplace_back(small.back().data(), small.back().size());
        };
        const int32_t sc[5] = {p.saved_len, p.mtp_mpos, p.mtp_mpos_lo, p.mtp_ring_max, p.mtp_w};
        add_small({{sc, sizeof sc}});
        for (const auto& c : p.ckpts) {
            const uint8_t ok = c.mtp_ok ? 1 : 0;
            const uint64_t bl = c.blob.size(), hl = c.hprev.size();
            add_small({{&ok, 1}, {&bl, 8}, {&hl, 8}});
            pieces.emplace_back(c.blob.data(), c.blob.size());
            pieces.emplace_back(c.hprev.data(), c.hprev.size() * 2);
        }
        const uint64_t dl = p.dsa_kv.size(), rl = p.mtp_ring.size();
        add_small({{&dl, 8}, {&rl, 8}});
        pieces.emplace_back(p.dsa_kv.data(), p.dsa_kv.size());
        pieces.emplace_back(p.mtp_ring.data(), p.mtp_ring.size());
        uint64_t plen = 0, phash = header_seed(e);
        for (const auto& pc : pieces) { plen += pc.second; phash = ncxd_hash64(pc.first, pc.second, phash); }
        const uint64_t need = header_bytes(e) + plen;
        if (need > cap_) { err = "larger than the disk cap"; return false; }
        char name[64];
        std::snprintf(name, sizeof name, "ncxconv-%016llx.bin", (unsigned long long)header_seed(e));
        const fs::path final_path = fs::path(dir_) / name, tmp_path = fs::path(dir_) / (std::string(name) + ".tmp");
        make_room(need, final_path);
        FILE* f = std::fopen(tmp_path.string().c_str(), "wb");
        if (!f) { err = "cannot write " + tmp_path.string(); return false; }
        bool ok = write_header(f, e, plen, phash);
        for (const auto& pc : pieces) ok = ok && put_big(f, pc.first, pc.second);
        ok = (std::fclose(f) == 0) && ok;
        std::error_code ec;
        if (!ok) { fs::remove(tmp_path, ec); err = "write failed (disk full?)"; return false; }
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].path == final_path) { entries_.erase(entries_.begin() + (long)i); break; }
        fs::rename(tmp_path, final_path, ec);
        if (ec) { fs::remove(tmp_path, ec); err = "cannot rename the file"; return false; }
        // earlier turns of this chat (their tokens are a strict prefix of this one) are superseded
        for (size_t i = 0; i < entries_.size();) {
            const auto& o = entries_[i];
            if (o.toks.size() < e.toks.size() && ncx_lcp(o.toks, e.toks, o.toks.size()) == o.toks.size() && ncx_imgs_match_live(o.imgs, e.imgs)) {
                fs::remove(o.path, ec); entries_.erase(entries_.begin() + (long)i);
            } else ++i;
        }
        e.path = final_path;
        e.bytes = need;
        e.stamp = ++clock_;
        entries_.push_back(std::move(e));
        return true;
    }

    // Reads entry idx into p (all checkpoints, KV, MTP ring).  A damaged file is removed.
    bool load(size_t idx, NcxParkedConv& p, std::string& err) {
        namespace fs = std::filesystem;
        Entry& en = entries_[idx];
        FILE* f = std::fopen(en.path.string().c_str(), "rb");
        Entry hdr;
        uint64_t plen = 0, phash = 0;
        bool ok = f && read_header(f, hdr, plen, phash) && hdr.toks == en.toks && hdr.ck_lens == en.ck_lens && hdr.ck_imgs == en.ck_imgs &&
                  hdr.imgs.size() == en.imgs.size() && same_imgs(hdr.imgs, en.imgs, en.imgs.size());
        uint64_t h = header_seed(en);
        auto rd = [&](void* dst, size_t n) { ok = ok && get_big(f, dst, n); if (ok) h = ncxd_hash64(dst, n, h); };
        int32_t sc[5] = {0, 0, 0, 0, 0};
        rd(sc, sizeof sc);
        p.toks = en.toks;
        p.imgs = en.imgs;
        p.saved_len = sc[0]; p.mtp_mpos = sc[1]; p.mtp_mpos_lo = sc[2]; p.mtp_ring_max = sc[3]; p.mtp_w = sc[4];
        p.ckpts.assign(en.ck_lens.size(), NcxCkpt());
        for (size_t k = 0; ok && k < en.ck_lens.size(); ++k) {
            NcxCkpt& c = p.ckpts[k];
            uint8_t s[17];
            rd(s, sizeof s);
            if (!ok) break;
            uint64_t bl = 0, hl = 0;
            std::memcpy(&bl, s + 1, 8); std::memcpy(&hl, s + 9, 8);
            if (bl > plen || hl > plen) { ok = false; break; }
            c.mtp_ok = s[0] != 0;
            c.toks.assign(en.toks.begin(), en.toks.begin() + std::min<size_t>(en.ck_lens[k], en.toks.size()));
            c.imgs.assign(en.imgs.begin(), en.imgs.begin() + en.ck_imgs[k]);
            c.blob.resize((size_t)bl);
            rd(c.blob.data(), c.blob.size());
            c.hprev.resize((size_t)hl);
            rd(c.hprev.data(), c.hprev.size() * 2);
        }
        uint8_t t2[16];
        rd(t2, sizeof t2);
        uint64_t dl = 0, rl = 0;
        if (ok) { std::memcpy(&dl, t2, 8); std::memcpy(&rl, t2 + 8, 8); if (dl > plen || rl > plen) ok = false; }
        if (ok) { p.dsa_kv.resize((size_t)dl); rd(p.dsa_kv.data(), p.dsa_kv.size()); }
        if (ok) { p.mtp_ring.resize((size_t)rl); rd(p.mtp_ring.data(), p.mtp_ring.size()); }
        if (f) std::fclose(f);
        if (!ok || h != phash) {
            std::error_code ec;
            fs::remove(en.path, ec);
            entries_.erase(entries_.begin() + (long)idx);
            ++dropped_;
            p = NcxParkedConv();
            err = "damaged file removed";
            return false;
        }
        en.stamp = ++clock_;
        std::error_code ec;
        fs::last_write_time(en.path, fs::file_time_type::clock::now(), ec);   // the next start sees it as recently used
        return true;
    }

private:
    static constexpr char kMagic[8] = {'N', 'C', 'X', 'C', 'O', 'N', 'V', '2'};
    uint64_t header_bytes(const Entry& e) const { return 8 + 8 + 4 + identity_.size() + 4 + e.toks.size() * 4 + 4 + e.ck_lens.size() * 8 + 4 + e.imgs.size() * 24 + 8 + 8; }
    static bool same_imgs(const std::vector<NcxImgSig>& a, const std::vector<NcxImgSig>& b, size_t n) {
        if (a.size() < n || b.size() < n) return false;
        for (size_t i = 0; i < n; ++i) if (a[i].hash != b[i].hash || a[i].bytes != b[i].bytes || a[i].n_tokens != b[i].n_tokens) return false;
        return true;
    }
    static std::vector<uint64_t> pack_imgs(const Entry& e) {
        std::vector<uint64_t> v;
        for (const auto& im : e.imgs) { v.push_back(im.hash); v.push_back(im.bytes); v.push_back((uint64_t)im.n_tokens); }
        return v;
    }
    // Seed of the payload hash: identity, tokens, checkpoints and pictures, so damage in the header is found too.  Also names the file.
    uint64_t header_seed(const Entry& e) const {
        const auto im = pack_imgs(e);
        uint64_t h = ncxd_hash64(e.toks.data(), e.toks.size() * sizeof(int), id_hash_);
        h = ncxd_hash64(im.data(), im.size() * 8, h);
        h = ncxd_hash64(e.ck_lens.data(), e.ck_lens.size() * 4, h);
        return ncxd_hash64(e.ck_imgs.data(), e.ck_imgs.size() * 4, h);
    }
    static bool put(FILE* f, const void* p, size_t n) { return n == 0 || std::fwrite(p, 1, n, f) == n; }
    static bool get(FILE* f, void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; }
    static bool put_big(FILE* f, const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        for (size_t o = 0; o < n; o += (64u << 20)) if (!put(f, b + o, std::min<size_t>(64u << 20, n - o))) return false;
        return true;
    }
    static bool get_big(FILE* f, void* p, size_t n) {
        uint8_t* b = (uint8_t*)p;
        for (size_t o = 0; o < n; o += (64u << 20)) if (!get(f, b + o, std::min<size_t>(64u << 20, n - o))) return false;
        return true;
    }
    bool write_header(FILE* f, const Entry& e, uint64_t plen, uint64_t phash) const {
        const auto im = pack_imgs(e);
        const uint32_t idlen = (uint32_t)identity_.size(), nt = (uint32_t)e.toks.size(), nc = (uint32_t)e.ck_lens.size(), ni = (uint32_t)e.imgs.size();
        return put(f, kMagic, 8) && put(f, &id_hash_, 8) && put(f, &idlen, 4) && put(f, identity_.data(), idlen) && put(f, &nt, 4) &&
               put(f, e.toks.data(), (size_t)nt * 4) && put(f, &nc, 4) && put(f, e.ck_lens.data(), (size_t)nc * 4) &&
               put(f, e.ck_imgs.data(), (size_t)nc * 4) && put(f, &ni, 4) && put(f, im.data(), im.size() * 8) && put(f, &plen, 8) && put(f, &phash, 8);
    }
    bool read_header(FILE* f, Entry& e, uint64_t& plen, uint64_t& phash) const {
        char magic[8];
        uint64_t idh = 0;
        uint32_t idlen = 0, nt = 0, nc = 0;
        if (!get(f, magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !get(f, &idh, 8) || idh != id_hash_ || !get(f, &idlen, 4) || idlen != identity_.size()) return false;
        std::string idb(idlen, '\0');
        if (idlen && !get(f, &idb[0], idlen)) return false;
        if (idb != identity_ || !get(f, &nt, 4) || nt == 0 || nt > (1u << 26)) return false;
        e.toks.assign(nt, 0);
        if (!get(f, e.toks.data(), (size_t)nt * 4) || !get(f, &nc, 4) || nc > 4096) return false;
        e.ck_lens.assign(nc, 0);
        e.ck_imgs.assign(nc, 0);
        uint32_t ni = 0;
        if (!get(f, e.ck_lens.data(), (size_t)nc * 4) || !get(f, e.ck_imgs.data(), (size_t)nc * 4) || !get(f, &ni, 4) || ni > 65536) return false;
        std::vector<uint64_t> im((size_t)ni * 3);
        if (!get(f, im.data(), im.size() * 8)) return false;
        for (size_t i = 0; i < ni; ++i) e.imgs.push_back(NcxImgSig{im[3 * i], im[3 * i + 1], (int)im[3 * i + 2]});
        for (uint32_t k = 0; k < nc; ++k) if (e.ck_lens[k] > nt || e.ck_imgs[k] > ni) return false;
        return get(f, &plen, 8) && get(f, &phash, 8);
    }
    // Frees room for `need` bytes (the file at `keep` is replaced, not counted): least recently used entries first.
    void make_room(uint64_t need, const std::filesystem::path& keep) {
        std::error_code ec;
        for (;;) {
            uint64_t t = 0;
            for (const auto& e : entries_) if (e.path != keep) t += e.bytes;
            if (t + need <= cap_) return;
            size_t v = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].path != keep && (v == entries_.size() || entries_[i].stamp < entries_[v].stamp)) v = i;
            if (v == entries_.size()) return;
            std::filesystem::remove(entries_[v].path, ec);
            entries_.erase(entries_.begin() + (long)v);
            ++evicted_;
        }
    }
    std::string dir_, identity_;
    uint64_t cap_ = 0, id_hash_ = 0, clock_ = 0;
    size_t dropped_ = 0, evicted_ = 0;
    std::vector<Entry> entries_;
};

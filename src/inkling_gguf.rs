use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: usize,
    pub span: usize,
}

#[derive(Debug)]
pub enum Meta { U(u64), S(String), Other }

pub struct Gguf {
    pub bytes: Mmap,
    pub tensors: BTreeMap<String, Tensor>,
    pub meta: BTreeMap<String, Meta>,
}
struct Reader<'a> { bytes: &'a [u8], pos: usize }
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("offset overflow")?;
        let s = self.bytes.get(self.pos..end).context("truncated GGUF")?;
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn string(&mut self) -> Result<&'a str> {
        let n = usize::try_from(self.u64()?)?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }
    fn scalar_width(k: u32) -> Option<usize> { match k {
        0|1|7 => Some(1), 2|3 => Some(2), 4|5|6 => Some(4), 10|11|12 => Some(8), _ => None
    }}
    fn value(&mut self, k: u32, depth: usize, keep: bool) -> Result<Meta> {
        ensure!(depth < 8, "metadata array nesting too deep");
        match k {
            8 => { let s = self.string()?; Ok(if keep {Meta::S(s.into())} else {Meta::Other}) },
            9 => {
                let ty = self.u32()?; let n = usize::try_from(self.u64()?)?;
                if let Some(w) = Self::scalar_width(ty) { self.take(n.checked_mul(w).context("array overflow")?)?; }
                else { ensure!(n <= self.bytes.len()/8, "invalid array length"); for _ in 0..n { self.value(ty, depth+1, false)?; } }
                Ok(Meta::Other)
            },
            _ => {
                let w = Self::scalar_width(k).with_context(|| format!("unknown GGUF metadata type {k}"))?;
                let b = self.take(w)?;
                if matches!(k, 0|2|4|7|10) { let mut a=[0;8]; a[..w].copy_from_slice(b); Ok(Meta::U(u64::from_le_bytes(a))) }
                else { Ok(Meta::Other) }
            }
        }
    }
}
impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // Caller must not modify or truncate a mapped model while the program is running.
        let bytes = unsafe { Mmap::map(&file)? };
        let mut r = Reader { bytes: &bytes, pos: 0 };
        ensure!(r.take(4)? == b"GGUF", "not GGUF");
        ensure!(r.u32()? == 3, "only little-endian GGUF v3 supported");
        let nt = usize::try_from(r.u64()?)?;
        let nk = usize::try_from(r.u64()?)?;
        ensure!(nt <= 100_000 && nk <= 100_000, "unreasonable header counts");
        let mut meta = BTreeMap::new();
        for _ in 0..nk {
            let name = r.string()?.to_owned(); let k = r.u32()?;
            ensure!(meta.insert(name, r.value(k, 0, true)?).is_none(), "duplicate metadata key");
        }
        let align = match meta.get("general.alignment") { Some(Meta::U(n)) => usize::try_from(*n)?, None => 32, _ => bail!("invalid alignment") };
        ensure!(align.is_power_of_two(), "invalid alignment");
        let mut raw = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = r.string()?.to_owned(); let rank = r.u32()?;
            ensure!((1..=4).contains(&rank), "invalid tensor rank");
            let mut dims = Vec::new();
            for _ in 0..rank { let d=r.u64()?; ensure!(d>0,"zero dimension"); dims.push(d); }
            let kind = r.u32()?; let offset = usize::try_from(r.u64()?)?;
            ensure!(offset % align == 0, "unaligned tensor {name}");
            raw.push((offset, name, dims, kind));
        }
        let base = r.pos.checked_add(align-1).context("alignment overflow")? & !(align-1);
        ensure!(base <= bytes.len(), "data start outside file");
        raw.sort_by_key(|v| v.0);
        let mut tensors = BTreeMap::new();
        for i in 0..raw.len() {
            let (relative, name, dims, kind) = &raw[i];
            let offset = base.checked_add(*relative).context("tensor offset overflow")?;
            let end = if i+1 < raw.len() { base.checked_add(raw[i+1].0).context("tensor end overflow")? } else { bytes.len() };
            ensure!(offset < end && end <= bytes.len(), "invalid tensor span {name}");
            // Span includes alignment padding. Exact packed length is validated by each decoder.
            ensure!(tensors.insert(name.clone(), Tensor { dims: dims.clone(), kind:*kind, offset, span:end-offset }).is_none(), "duplicate tensor {name}");
        }
        // NEXUS_LOOP_COMPAT: map mainline controller names into the native graph namespace.
        if matches!(meta.get("general.architecture"), Some(Meta::S(s)) if s == "inkling2_loop") {
            ensure!(tensors.len() == 744, "unsupported mainline tensor count");
            for l in 6..18 {
                for (from, to) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                    for op in ["down", "gain", "forget"] {
                        let a = format!("blk.{l}.loop_{from}_ctrl_{op}.weight");
                        let b = format!("blk.{l}.loop_{to}_{op}.weight");
                        let t = tensors.remove(&a).with_context(|| format!("missing mainline controller {a}"))?;
                        ensure!(tensors.insert(b.clone(), t).is_none(), "duplicate controller {b}");
                    }
                }
            }
        }
        Ok(Self {bytes,tensors,meta})
    }
    pub fn uint(&self, name:&str)->Result<u64> { match self.meta.get(name) { Some(Meta::U(v))=>Ok(*v), _=>bail!("missing integer {name}") } }
    pub fn text(&self, name:&str)->Result<&str> { match self.meta.get(name) { Some(Meta::S(v))=>Ok(v), _=>bail!("missing string {name}") } }
    pub fn q8_matrix(&self,name:&str)->Result<(&[u8],usize,usize)> {
        let t=self.tensors.get(name).with_context(||format!("missing tensor {name}"))?;
        ensure!(t.kind==8 && t.dims.len()==2,"expected Q8_0 matrix");
        let cols=usize::try_from(t.dims[0])?; let rows=usize::try_from(t.dims[1])?;
        ensure!(cols%32==0,"invalid Q8_0 row size");
        let n=(cols/32).checked_mul(34).and_then(|v|v.checked_mul(rows)).context("matrix size overflow")?;
        ensure!(n<=t.span,"truncated Q8_0 tensor");
        Ok((&self.bytes[t.offset..t.offset+n],rows,cols))
    }
}

pub fn physical_layer(visit:usize)->Option<usize> { match visit {0..=5=>Some(visit),6..=41=>Some(6+(visit-6)%12),42..=47=>Some(visit-24),_=>None} }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn loop_mapping() {
        let visits:Vec<_>=(0..48).map(|v|physical_layer(v).unwrap()).collect();
        let expected:Vec<_>=(0..6).chain((0..3).flat_map(|_|6..18)).chain(18..24).collect();
        assert_eq!(visits,expected); assert_eq!(physical_layer(48),None);
    }
    #[test] fn reader_rejects_truncation() { let mut r=Reader{bytes:&[1,2,3],pos:0}; assert!(r.u32().is_err()); }
    #[test] fn skip_string_array() { let mut b=Vec::new(); b.extend(8u32.to_le_bytes());b.extend(2u64.to_le_bytes()); for s in ["abc","xyz"] {b.extend(3u64.to_le_bytes());b.extend(s.as_bytes());} let mut r=Reader{bytes:&b,pos:0};r.value(9,0,true).unwrap();assert_eq!(r.pos,b.len()); }
}

use std::io::{self, Write};
use tokenizers::tokenizer::{
    DecodeStream, DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper,
    PreTokenizerWrapper,
};

type InklingStream<'a> = DecodeStream<'a, ModelWrapper, NormalizerWrapper, PreTokenizerWrapper,
    PostProcessorWrapper, DecoderWrapper>;

struct TokenOutput<'a> {
    tokenizer: Option<&'a tokenizers::Tokenizer>,
    stream: Option<InklingStream<'a>>,
    emitted_bytes: usize,
}

impl<'a> TokenOutput<'a> {
    fn new(tokenizer: Option<&'a tokenizers::Tokenizer>, stream: bool) -> Result<Self> {
        ensure!(!stream || tokenizer.is_some(), "--stream requires --tokenizer");
        Ok(Self {
            tokenizer,
            stream: tokenizer.filter(|_| stream).map(|t| t.decode_stream(false)),
            emitted_bytes: 0,
        })
    }

    fn emit(&mut self, generated: &mut Vec<u32>, id: u32, score: f32) -> Result<()> {
        self.emit_to(generated,id,score,&mut io::stdout().lock())
    }

    fn emit_to(&mut self, generated: &mut Vec<u32>, id: u32, score: f32, out: &mut impl Write) -> Result<()> {
        generated.push(id);
        if let Some(stream) = &mut self.stream {
            if let Some(chunk) = stream.step(id).map_err(|e| anyhow!("decode: {e}"))? {
                out.write_all(chunk.as_bytes())?;
                out.flush()?;
                self.emitted_bytes += chunk.len();
            }
        } else {
            writeln!(out, "token {} = {id} logit={score:.6}", generated.len())?;
        }
        Ok(())
    }

    fn finish(&self, ids: &[u32]) -> Result<()> {
        self.finish_to(ids,&mut io::stdout().lock())
    }

    fn finish_to(&self, ids: &[u32], out: &mut impl Write) -> Result<()> {
        if let Some(tokenizer) = self.tokenizer {
            let text = tokenizer.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))?;
            if self.stream.is_some() {
                let suffix = text.get(self.emitted_bytes..).context("invalid streaming boundary")?;
                out.write_all(suffix.as_bytes())?;
            } else {
                writeln!(out,"text: {text}")?;
            }
        }
        Ok(())
    }
}

fn chat_prompt(text: &str, effort: &str) -> Result<String> {
    let level = match effort {
        "none" => "0", "minimal" => "0.1", "low" => "0.2", "medium" => "0.7",
        "high" => "0.9", "xhigh" | "max" => "0.99",
        _ => anyhow::bail!("unknown reasoning effort {effort}"),
    };
    ensure!(!text.contains("<|"), "reserved chat control token in user message");
    Ok(format!("<|message_system|><|content_text|>Thinking effort level: {level}<|end_message|><|message_user|><|content_text|>{text}<|end_message|>"))
}

fn softcap(raw: f32) -> f32 {
    30.0 * (raw / 30.0).tanh()
}

fn greedy_raw(raw: &[f32]) -> Result<(u32, f32)> {
    ensure!(!raw.is_empty(), "empty logits");
    let mut best = (0, f32::NEG_INFINITY);
    // tanh(x) <= x for x >= 0. Leave a rounding margin at the softcap boundary.
    let mut floor = f32::NEG_INFINITY;
    for (i, &value) in raw.iter().enumerate() {
        ensure!(value.is_finite(), "graph nonfinite logits");
        if value < floor { continue; }
        let capped = softcap(value);
        if !capped.total_cmp(&best.1).is_lt() {
            best = (i as u32, capped);
            if capped > 1e-4 { floor = capped - 1e-4; }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod output_tests {
    use super::*;

    fn reference(raw: &[f32]) -> (u32, f32) {
        let capped: Vec<_> = raw.iter().copied().map(softcap).collect();
        let i = greedy_index(&capped).unwrap();
        (i, capped[i as usize])
    }

    #[test]
    fn screened_argmax_matches_full_softcap() {
        for set in [
            vec![0., -0., 0., -0.], vec![-0., -0.], vec![-40., -35., -40.],
            vec![f32::MAX, 1e8, 9e7], vec![31., 30.999998, 31.],
            vec![f32::from_bits(1), 0., -1e-20],
        ] {
            let got = greedy_raw(&set).unwrap();
            let want = reference(&set);
            assert_eq!((got.0,got.1.to_bits()),(want.0,want.1.to_bits()));
        }
        for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(greedy_raw(&[20.,invalid]).is_err());
        }
        assert!(greedy_raw(&[]).is_err());
        let scores: Vec<f32> = serde_json::from_reader(std::fs::File::open("assets/first-logits.json").unwrap()).unwrap();
        for group in scores.chunks(257).chain(std::iter::once(scores.as_slice())) {
            assert_eq!(greedy_raw(group).unwrap(), reference(group));
        }
    }

    #[test]
    fn streamed_bytes_match_native_decode() {
        let tok = tokenizers::Tokenizer::from_file("assets/inkling-tokenizer.json").unwrap();
        let template = chat_prompt("ماتین 👋🏽\nFinish the proof.", "xhigh").unwrap();
        assert!(template.contains("Thinking effort level: 0.99<|end_message|>"));
        let ids = tok.encode(template.as_str(),false).unwrap().get_ids().to_vec();
        assert_eq!(ids[0],200002);
        let bytes = tok.get_vocab(false);
        // Single ByteLevel tokens for an incomplete UTF-8 lead and its continuation.
        let lead = bytes["Ã"];
        let tail = bytes["©"];
        for sequence in [ids, vec![200001,200008,lead,tail,200010,200001,200004,lead,200006],vec![tail,lead],vec![lead]] {
            let mut output = TokenOutput::new(Some(&tok),true).unwrap();
            let mut generated = vec![];
            let mut actual = vec![];
            for id in sequence { output.emit_to(&mut generated,id,0.,&mut actual).unwrap(); }
            output.finish_to(&generated,&mut actual).unwrap();
            assert_eq!(actual, tok.decode(&generated,false).unwrap().as_bytes());
        }
    }

    #[test]
    #[ignore = "host selection benchmark on checked-in Inkling logits"]
    fn bench_greedy_selection() {
        let scores: Vec<f32> = serde_json::from_reader(std::fs::File::open("assets/first-logits.json").unwrap()).unwrap();
        let mut samples = [vec![],vec![]];
        for trial in 0..21 {
            for mode in [trial%2, (trial+1)%2] {
                let timer = Instant::now();
                for _ in 0..32 {
                    let raw = std::hint::black_box(scores.as_slice());
                    std::hint::black_box(if mode==0 { reference(raw) } else { greedy_raw(raw).unwrap() });
                }
                samples[mode].push(timer.elapsed().as_secs_f64()*1e6/32.);
            }
        }
        for times in &mut samples { times.sort_by(f64::total_cmp); }
        println!("full softcap+greedy {:.1} us, screened greedy {:.1} us (median per 200058 logits)",samples[0][10],samples[1][10]);
    }
}

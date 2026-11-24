/** The browser's codeOf / pLo must agree with the Python quantizer (web/worker/lnqweb_quant.py)
 *  at every probe, including the bin edges. Run: deno test -A --no-check web/test/annotate/ */
import { codeOf, pLo } from "../../annotate/quant.ts";

Deno.test("quant parity with lnqweb_quant.py", async () => {
  const py = new Deno.Command(`${Deno.env.get("HOME")}/lnq-data/qc-venv/bin/python`, {
    args: ["-I", new URL("../../worker/lnqweb_quant.py", import.meta.url).pathname], stdout: "piped",
  });
  const fx = JSON.parse(new TextDecoder().decode((await py.output()).stdout));
  for (const p of fx.probes) {
    if (codeOf(p.p) !== p.code) throw new Error(`codeOf(${p.p}) = ${codeOf(p.p)}, python ${p.code}`);
    if (Math.abs(pLo(p.code) - p.p_lo) > 1e-12 * Math.max(1, p.p_lo)) throw new Error(`pLo(${p.code}) ${pLo(p.code)} vs ${p.p_lo}`);
    // p_lo(k) is the bin's lower edge: it maps back to k
    if (p.code > 0 && codeOf(pLo(p.code) * (1 + 1e-12)) !== p.code) throw new Error(`edge ${p.code}`);
  }
});

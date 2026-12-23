"""Export a self-contained SVG and PNG overview for the audited large-v3 release."""
from html import escape
import json
import os
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / 'out'
SHA = '06f233fe06e710322aca913c1bc4249a0d71fce1'
INK, MUTED, AUDIO, TEXT, KV = '#132941', '#465f75', '#006d68', '#334fa5', '#a9510d'


def overview(audit):
    model = audit['topology']['model']
    assert model['repo_id'] == 'openai/whisper-large-v3' and model['commit'] == SHA
    assert audit['validation_errors'] == []
    cfg, tensors = model['config'], model['weight_index']
    assert [cfg[k] for k in ['d_model', 'num_mel_bins', 'encoder_layers', 'decoder_layers', 'encoder_ffn_dim',
                             'decoder_ffn_dim', 'encoder_attention_heads', 'decoder_attention_heads',
                             'max_source_positions', 'max_target_positions', 'vocab_size']] == [
                                 1280, 128, 32, 32, 5120, 5120, 20, 20, 1500, 448, 51866]
    p = cfg['preprocessor_config']
    assert [p[k] for k in ['sampling_rate', 'n_fft', 'hop_length', 'chunk_length', 'nb_max_frames']] == [16000, 400, 160, 30, 3000]
    assert tensors['total_parameters'] == 1543490560 and tensors['tensor_count'] == 1259
    assert 'proj_out.weight' not in tensors['tensors'] and cfg.get('tie_word_embeddings', True)
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1120" viewBox="0 0 1800 1120" lang="zh-CN" role="img" aria-labelledby="title description">
<title id="title">Whisper large-v3 模型拓扑</title>
<desc id="description">32 层双向编码器生成音频记忆。32 层因果解码器的每一层通过交叉注意力读取音频，输出词表 logits。</desc>
<style>text{font-family:Inter,Arial,'Noto Sans CJK SC','Microsoft YaHei',sans-serif}.data{font-family:'DejaVu Sans Mono',monospace}</style>
<rect width="1800" height="1120" fill="#f8fafc"/>''']
    emit = parts.append

    def txt(x, y, value, size=22, color=INK, weight=400, align='start', kind=''):
        emit(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}" class="{kind}">{escape(value)}</text>')

    def rect(x, y, w, h, fill, stroke='none', radius=14):
        emit(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>')

    def line(d, color, dashed=False):
        dash = 'stroke-dasharray="8 7"' if dashed else ''
        emit(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" {dash} marker-end="url(#a{color[1:]})"/>')

    def card(x, y, w, title, sub, data, color=AUDIO, fill='white'):
        rect(x, y, w, 134, fill, '#95c5c1' if color == AUDIO else '#adbae0')
        mid = x + w / 2
        txt(mid, y+39, title, 24, color, 700, 'middle')
        txt(mid, y+78, sub, 20, INK, 400, 'middle')
        txt(mid, y+111, data, 19, MUTED, 400, 'middle', 'data')

    emit('<defs>')
    for c in (AUDIO, TEXT, KV):
        emit(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="{c}"/></marker>')
    emit('</defs>')
    # The waveform is a decorative mark, independent of any recording.
    for j, h in enumerate((14, 30, 48, 25, 64, 44, 19, 38, 10)):
        rect(60 + 10*j, 80 - h/2, 6, h, AUDIO, radius=3)
    txt(174, 75, 'Whisper large-v3', 50, INK, 700)
    txt(176, 115, '语音识别与翻译   /   编码器和解码器的张量流', 23, MUTED)
    txt(1740, 67, '1,543,490,560 个参数   ·   隐藏宽度 1280', 24, INK, 700, 'end')
    txt(1740, 110, '每层注意力 20 头 × 64 维   ·   每个子层使用前置 LayerNorm 和残差连接', 21, MUTED, 400, 'end')
    rect(46, 159, 1708, 312, '#eaf6f4', radius=24)
    txt(74, 208, '01   音频编码', 29, AUDIO, 700)
    txt(1720, 205, '以 30 秒音频窗口为例   ·   3000 帧经卷积降采样为 1500 个位置', 21, AUDIO, 400, 'end')
    card(74, 274, 247, '波形输入', '单声道 · 16 kHz', '[B,480000]')
    card(365, 274, 261, 'Log-Mel 特征', 'STFT 400 · 帧移 160', '[B,128,3000]')
    card(670, 274, 309, '两次 Conv1d + GELU', '核宽 3 · 步长依次为 1、2', '[B,1280,1500]')
    card(1023, 274, 344, '编码器层 × 32', '双向自注意力 → 前馈网络', '1280 → 5120 → 1280')
    card(1411, 274, 309, '音频记忆', '最终 LayerNorm', '[B,1500,1280]', AUDIO, '#d3efea')
    for x in (321, 626, 979, 1367):
        line(f'M{x} 341h41', AUDIO)
    txt(75, 448, '模型外部处理   ·   提取 128 个 Mel 频带并做对数归一化', 20, MUTED)
    txt(670, 448, '卷积后交换时间轴与通道轴，叠加固定正弦位置编码', 20, MUTED)
    rect(46, 520, 1708, 341, '#edf1fb', radius=24)
    txt(74, 573, '02   文本解码', 29, TEXT, 700)
    txt(318, 572, '已生成的 token 与控制符共同构成输入序列', 21, TEXT)
    rect(553, 591, 815, 217, '#dde6fb', '#c0ceed', 18)
    txt(576, 625, '解码器层 × 32', 21, TEXT, 700)
    card(74, 647, 184, 'Token ID', '当前输入', '[B,T]', TEXT)
    card(294, 647, 221, '词嵌入', '加可学习位置向量', '[B,T,1280]', TEXT)
    card(575, 647, 219, '因果自注意力', '仅可读当前位置及之前', 'Q, K, V', TEXT)
    card(831, 647, 237, '交叉注意力', 'Q 来自解码器', 'K, V ← audio', AUDIO)
    card(1105, 647, 240, '前馈网络', 'Linear → GELU → Linear', '1280→5120→1280', TEXT)
    card(1406, 647, 314, '词表分数 · Logits', '最终 LayerNorm → 共享投影', '[B,T,51866]', TEXT, '#e4ebff')
    for start, end in [(258, 294), (515, 575), (794, 831), (1068, 1105), (1345, 1406)]:
        line(f'M{start} 714H{end-3}', TEXT)
    line('M1565 408V495H949V644', AUDIO)
    txt(976, 551, '音频记忆送入每一层，分别投影为 K 和 V', 22, AUDIO, 600)
    line('M405 781V833H1563V784', KV, True)
    rect(812, 811, 340, 42, '#edf1fb')
    txt(982, 840, '共享同一份词嵌入权重', 21, KV, 600, 'middle')
    txt(70, 918, '逐步生成时的 KV 缓存', 26, INK, 700)
    txt(1730, 917, 'B 为批量大小，P 为历史 token 数，T 为本次输入长度，P + T ≤ 448', 21, MUTED, 400, 'end')
    rect(62, 943, 815, 72, 'white', '#d6e0f3')
    rect(905, 943, 825, 72, 'white', '#cee3e2')
    txt(88, 988, '自注意力逐步追加文本 K/V', 22, TEXT, 600)
    txt(846, 988, '[B,20,P+T,64]', 23, TEXT, 500, 'end', 'data')
    txt(935, 988, '交叉注意力复用同一段音频的 K/V', 22, AUDIO, 600)
    txt(1699, 988, '[B,20,1500,64]', 23, AUDIO, 500, 'end', 'data')
    txt(70, 1075, 'openai/whisper-large-v3  ·  HF '+SHA[:12], 19, MUTED, kind='data')
    txt(1730, 1075, '配置与 1,259 个权重张量的名称、形状已核对   ·   语言、任务及时间戳由生成流程控制', 19, MUTED, 400, 'end')
    emit('</svg>')
    return chr(10).join(parts) + chr(10)


def main():
    audit = json.loads((OUT / 'whisper-large-v3.audit.json').read_text(encoding='utf-8'))
    path = OUT / 'whisper-large-v3.svg'
    path.write_text(overview(audit), encoding='utf-8')
    with sync_playwright() as pw:
        exe = os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('google-chrome') or shutil.which('chromium')
        browser = pw.chromium.launch(executable_path=exe)
        page = browser.new_page(offline=True, viewport={'width': 1800, 'height': 1120}, device_scale_factor=1.5)
        page.goto(path.as_uri())
        page.evaluate('document.fonts.ready')
        page.locator('svg').screenshot(path=path.with_suffix('.png'))
        browser.close()


if __name__ == '__main__':
    main()

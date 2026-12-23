"""Revision-pinned SVG overview for the Whisper large-v3 topology."""
from html import escape

from ..models import ModelSpec
from .whisper import whisper_shapes

INK, MUTED, AUDIO, TEXT, KV = '#132941', '#465f75', '#006d68', '#334fa5', '#a9510d'


def render_whisper_overview(model: ModelSpec) -> str:
    """Draw the same validated shapes as the interactive large-v3 graphs."""
    shapes = whisper_shapes(model.config)
    pre = model.config.get('preprocessor_config') or {}
    header = model.weight_index or {}
    has_header = bool(
        model.commit and header.get('commit') == model.commit
        and header.get('header_sha256') and header.get('tensors')
        and header.get('tensor_count') == len(header['tensors'])
        and header.get('total_parameters')
    )
    width = shapes['d_model']
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1120" viewBox="0 0 1800 1120" lang="zh-CN" role="img" class="whisper-overview" aria-labelledby="overview-title overview-description">
<title id="overview-title">Whisper large-v3 模型拓扑</title>
<desc id="overview-description">32 层双向编码器生成音频记忆。32 层因果解码器的每一层通过交叉注意力读取音频，输出词表 logits。</desc>
<style>.whisper-overview text{font-family:Inter,Arial,'Noto Sans CJK SC','Microsoft YaHei',sans-serif}.whisper-overview .data{font-family:'DejaVu Sans Mono',monospace}</style>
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
    params = f"{header['total_parameters']:,} 个参数   ·   " if has_header else ''
    txt(1740, 67, f"{params}隐藏宽度 {width}", 24, INK, 700, 'end')
    heads = f"{shapes['decoder_heads']} 头 × {shapes['decoder_head_dim']} 维"
    txt(1740, 110, f'每层注意力 {heads}   ·   每个子层使用前置 LayerNorm 和残差连接', 21, MUTED, 400, 'end')
    rect(46, 159, 1708, 312, '#eaf6f4', radius=24)
    txt(74, 208, '01   音频编码', 29, AUDIO, 700)
    window = pre.get('chunk_length', 30)
    txt(1720, 205, f"以 {window} 秒音频窗口为例   ·   {shapes['frames']} 帧经卷积降采样为 {shapes['source_positions']} 个位置", 21, AUDIO, 400, 'end')
    card(74, 274, 247, '波形输入', f"单声道 · {shapes['sample_rate'] / 1000:g} kHz", f"[B,{shapes['n_samples']}]")
    card(365, 274, 261, 'Log-Mel 特征', f"STFT {pre.get('n_fft', 400)} · 帧移 {pre.get('hop_length', 160)}", shapes['input_features'])
    card(670, 274, 309, '两次 Conv1d + GELU', '核宽 3 · 步长依次为 1、2', shapes['conv_features'])
    card(1023, 274, 344, f"编码器层 × {shapes['encoder_layers']}", '双向自注意力 → 前馈网络', f"{width} → {shapes['encoder_ffn_dim']} → {width}")
    card(1411, 274, 309, '音频记忆', '最终 LayerNorm', shapes['memory'], AUDIO, '#d3efea')
    for x in (321, 626, 979, 1367):
        line(f'M{x} 341h41', AUDIO)
    txt(75, 448, f"模型外部处理   ·   提取 {shapes['mel_bins']} 个 Mel 频带并做对数归一化", 20, MUTED)
    txt(670, 448, '卷积后交换时间轴与通道轴，叠加固定正弦位置编码', 20, MUTED)
    rect(46, 520, 1708, 341, '#edf1fb', radius=24)
    txt(74, 573, '02   文本解码', 29, TEXT, 700)
    txt(318, 572, '已生成的 token 与控制符共同构成输入序列', 21, TEXT)
    rect(553, 591, 815, 217, '#dde6fb', '#c0ceed', 18)
    txt(576, 625, f"解码器层 × {shapes['decoder_layers']}", 21, TEXT, 700)
    card(74, 647, 184, 'Token ID', '当前输入', shapes['token_ids'], TEXT)
    card(294, 647, 221, '词嵌入', '加可学习位置向量', shapes['decoder_states'], TEXT)
    card(575, 647, 219, '因果自注意力', '仅可读当前位置及之前', 'Q, K, V', TEXT)
    card(831, 647, 237, '交叉注意力', 'Q 来自解码器', 'K, V ← audio', AUDIO)
    card(1105, 647, 240, '前馈网络', 'Linear → GELU → Linear', f"{width}→{shapes['decoder_ffn_dim']}→{width}", TEXT)
    card(1406, 647, 314, '词表分数 · Logits', '最终 LayerNorm → 共享投影', shapes['logits'], TEXT, '#e4ebff')
    for start, end in [(258, 294), (515, 575), (794, 831), (1068, 1105), (1345, 1406)]:
        line(f'M{start} 714H{end-3}', TEXT)
    line('M1565 408V495H949V644', AUDIO)
    txt(976, 551, '音频记忆送入每一层，分别投影为 K 和 V', 22, AUDIO, 600)
    line('M405 781V833H1563V784', KV, True)
    rect(812, 811, 340, 42, '#edf1fb')
    txt(982, 840, '共享同一份词嵌入权重', 21, KV, 600, 'middle')
    txt(70, 918, '逐步生成时的 KV 缓存', 26, INK, 700)
    txt(1730, 917, f"B 为批量大小，P 为历史 token 数，T 为本次输入长度，P + T ≤ {shapes['target_positions']}", 21, MUTED, 400, 'end')
    rect(62, 943, 815, 72, 'white', '#d6e0f3')
    rect(905, 943, 825, 72, 'white', '#cee3e2')
    txt(88, 988, '自注意力逐步追加文本 K/V', 22, TEXT, 600)
    txt(846, 988, shapes['self_kv'], 23, TEXT, 500, 'end', 'data')
    txt(935, 988, '交叉注意力复用同一段音频的 K/V', 22, AUDIO, 600)
    txt(1699, 988, shapes['cross_kv'], 23, AUDIO, 500, 'end', 'data')
    revision = f'  ·  HF {model.commit[:12]}' if model.commit else ''
    txt(70, 1075, model.repo_id + revision, 19, MUTED, kind='data')
    evidence = f"配置与 {header['tensor_count']:,} 个权重张量的名称、形状已核对" if has_header else '结构依据模型配置'
    txt(1730, 1075, evidence + '   ·   语言、任务及时间戳由生成流程控制', 19, MUTED, 400, 'end')
    emit('</svg>')
    return '\n'.join(parts) + '\n'

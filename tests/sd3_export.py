"""Export a fixed SD3.5 Large topology overview as self-contained SVG and PNG."""
import html
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
import os
import shutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'


def main():
    audit=json.loads((OUT/'stable-diffusion-3.5-large.audit.json').read_text())
    assert not audit['validation_errors']
    assert audit['topology']['model']['commit']=='371acb7e6e7999a3f8b9e17e4582105f3633a0ef'
    parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1150" viewBox="0 0 1800 1150" role="img" aria-label="Stable Diffusion 3.5 Large model topology">
    <defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#537297"/></marker></defs>
    <style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#203552} .small{font-size:17px;fill:#536780}.label{font-size:23px;font-weight:700}.line{fill:none;stroke:#537297;stroke-width:2.8;marker-end:url(#arrow)}.note{font-size:18px;fill:#526780}</style>
    <rect width="1800" height="1150" fill="#eef3fa"/><rect x="35" y="35" width="1730" height="1080" rx="22" fill="white"/>
    <text x="75" y="93" font-size="35" font-weight="800">Stable Diffusion 3.5 Large</text>
    <text x="75" y="130" class="note">模型拓扑 · 三路文本编码 → MMDiT 联合注意力 → FlowMatch Euler → VAE</text>
    <text x="75" y="165" class="small">固定提交 371acb7e6e79 · 示例输出 1024×1024 · T5 长度 256 · B 为 CFG 扩展前批量</text>
    <line x1="75" y1="190" x2="1725" y2="190" stroke="#d9e3f0"/>
    ''']
    def text(x,y,label,size=20,fill='#203552',weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}">{html.escape(label)}</text>')
    def card(x,y,w,h,title,lines,color='#f4f0ff',border='#9a80d4'):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}" stroke="{border}" stroke-width="1.8"/>')
        text(x+19,y+33,title,23,weight=700)
        for i,line in enumerate(lines):text(x+19,y+65+i*28,line,18)
    def arrow(d,dashed=False):
        parts.append(f'<path d="{d}" class="line"'+(' stroke-dasharray="7 5"' if dashed else '')+'/>')
    card(75,225,250,90,'Prompt', ['三个 tokenizer'],color='#f2f6fc',border='#afc2da')
    card(395,215,310,105,'CLIP-L · 12 层',['77 × 768','pooled 768'])
    card(395,350,310,105,'CLIP-G · 32 层',['77 × 1280','pooled 1280'])
    card(395,485,310,105,'T5-XXL · 24 层',['256 × 4096','encoder only'])
    arrow('M325 270 H355 V267 H395');arrow('M355 270 V402 H395');arrow('M355 402 V537 H395')
    card(790,270,360,180,'文本条件拼接',['CLIP 通道拼接 → 2048','补零 → 4096，再拼 T5 序列','context [B,333,4096]','pooled [B,2048]'],color='#ecf8f6',border='#75b8ae')
    arrow('M705 267 H750 V310 H790');arrow('M705 402 H750 V350 H790');arrow('M705 537 H770 V415 H790')
    card(1240,270,440,180,'MMDiT · 38 层',['38 头 × 64 = 2432 隐藏维','图像 token 4096，文本 token 333','Q/K RMSNorm + 双向联合注意力','patch 2×2 · 无额外 attn2 分支'])
    arrow('M1150 360 H1240')
    card(850,500,300,100,'当前 latent z_t',['[B,16,128,128]'],color='#f2f6fc',border='#afc2da')
    arrow('M1150 550 H1190 V425 H1240')
    card(1240,505,440,115,'FlowMatch Euler + 可选 CFG',['CFG: 负/正条件与 latent 组成 2B','单次共享 Transformer → chunk(2) → Euler'],color='#fff5e9',border='#d5aa6c')
    arrow('M1460 450 V505');arrow('M1150 570 H1240')
    card(1240,675,440,115,'VAE 解码 → RGB 图像',['z / 1.5305 + 0.0609 → Decoder','[B,3,1024,1024]'],color='#ecf8f6',border='#75b8ae')
    arrow('M1460 620 V675')
    text(1500,655,'最后一步后解码',18)
    arrow('M1680 560 H1720 V220 H1460 V270',True)
    text(1185,215,'下一 timestep 继续去噪',17)
    parts.append('<rect x="75" y="635" width="1080" height="352" rx="15" fill="#f8faff" stroke="#d6e1f0"/>')
    text(100,676,'MMDiT 内部数据流',25,weight=700)
    text(100,714,'latent → Conv2d(2×2) + 位置编码 → [B,4096,2432]',20)
    text(100,750,'context → Linear(4096→2432) · timestep MLP + pooled-text MLP',20)
    card(105,780,270,116,'Joint Blocks 0–36',['图像与文本双流更新','AdaLN → 联合 SDPA'],color='#f4f0ff')
    card(435,780,270,116,'Joint Block 37',['context_pre_only=True','仅返回图像流'],color='#f4f0ff')
    card(765,780,350,116,'预测输出',['AdaLN → Linear(2432→64)','Unpatchify → 16 通道 latent'],color='#f4f0ff')
    arrow('M375 838 H435');arrow('M705 838 H765')
    text(105,936,'常规块保留两条流各自的注意力残差、调制 LayerNorm 和 GELU MLP 残差。',19)
    text(1240,850,'迭代是采样步骤之间的状态传递。',19)
    text(1240,884,'Transformer 输出流匹配速度预测。',19)
    text(1240,918,'VAE 接收最后一次 Euler 更新的 latent。',19)
    parts.append('<line x1="75" y1="1010" x2="1725" y2="1010" stroke="#d9e3f0"/>')
    text(75,1048,'证据 · 7 份配置及权重索引与官方固定提交的 Git blob OID 一致。交互 HTML 提供分层结构、形状及来源。',18)
    text(75,1080,'边界 · 静态架构与 meta 张量形状已核对。未加载预训练权重，未评估出图质量。CLIP/T5 与 VAE 重复层保留摘要。',18)
    parts.append('</svg>')
    path=OUT/'sd35-overview.svg';path.write_text(''.join(parts))
    with sync_playwright() as pw:
        exe=os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('google-chrome') or shutil.which('chromium')
        browser=pw.chromium.launch(executable_path=exe)
        page=browser.new_page(offline=True,viewport={'width':1800,'height':1150},device_scale_factor=1)
        page.goto(path.resolve().as_uri());page.locator('svg').screenshot(path=OUT/'sd35-overview.png')
        browser.close()
    print(path)


if __name__=='__main__':main()

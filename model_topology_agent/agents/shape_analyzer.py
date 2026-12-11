class ShapeAnalyzer:
    """Derive symbolic Prefill/Decode shape facts from config; never guesses missing dims."""
    def run(self, config: dict) -> dict:
        h=config.get('hidden_size','H'); q=config.get('num_attention_heads','n_q')
        kv=config.get('num_key_value_heads',q)
        d=config.get('head_dim', (h//q if isinstance(h,int) and isinstance(q,int) and q else 'd'))
        vocab=config.get('vocab_size','V')
        experts=config.get('num_local_experts',config.get('n_routed_experts',None))
        topk=config.get('num_experts_per_tok',config.get('num_experts_per_token',None))
        return {'hidden_size':h,'vocab_size':vocab,'query_heads':q,'kv_heads':kv,'head_dim':d,
          'prefill':{'input':'[S]','hidden':f'[S, {h}]','q':f'[{q}, S, {d}]','kv':f'[{kv}, S, {d}]','scores':f'[{q}, S, S]'},
          'decode':{'input':'[1]','hidden':f'[1, {h}]','q':f'[{q}, 1, {d}]','kv':f'[{kv}, S_ctx+1, {d}]','scores':f'[{q}, 1, S_ctx+1]'},
          'moe':{'experts':experts,'top_k':topk},
          'unknowns':[k for k in ('hidden_size','num_attention_heads','num_key_value_heads','vocab_size') if k not in config]}

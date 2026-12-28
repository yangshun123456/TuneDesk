export namespace adapter {
	
	export class CheckpointInfo {
	    filename: string;
	    full_path: string;
	    step: number;
	    size_bytes: number;
	    is_final: boolean;
	    val_loss?: number;
	    train_loss?: number;
	    rank?: number;
	
	    static createFrom(source: any = {}) {
	        return new CheckpointInfo(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.filename = source["filename"];
	        this.full_path = source["full_path"];
	        this.step = source["step"];
	        this.size_bytes = source["size_bytes"];
	        this.is_final = source["is_final"];
	        this.val_loss = source["val_loss"];
	        this.train_loss = source["train_loss"];
	        this.rank = source["rank"];
	    }
	}
	export class AdapterRecord {
	    id: string;
	    name: string;
	    run_id: string;
	    base_model_id: string;
	    base_model_name: string;
	    adapter_path: string;
	    best_checkpoint: string;
	    format: string;
	    notes: string;
	    size_bytes: number;
	    checkpoints: CheckpointInfo[];
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new AdapterRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.name = source["name"];
	        this.run_id = source["run_id"];
	        this.base_model_id = source["base_model_id"];
	        this.base_model_name = source["base_model_name"];
	        this.adapter_path = source["adapter_path"];
	        this.best_checkpoint = source["best_checkpoint"];
	        this.format = source["format"];
	        this.notes = source["notes"];
	        this.size_bytes = source["size_bytes"];
	        this.checkpoints = this.convertValues(source["checkpoints"], CheckpointInfo);
	        this.created_at = source["created_at"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	
	export class CompareRequest {
	    base_model_id: string;
	    adapter_id: string;
	    checkpoint: string;
	    system_prompt: string;
	    prompt: string;
	    temperature: number;
	    max_tokens: number;
	
	    static createFrom(source: any = {}) {
	        return new CompareRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.base_model_id = source["base_model_id"];
	        this.adapter_id = source["adapter_id"];
	        this.checkpoint = source["checkpoint"];
	        this.system_prompt = source["system_prompt"];
	        this.prompt = source["prompt"];
	        this.temperature = source["temperature"];
	        this.max_tokens = source["max_tokens"];
	    }
	}
	export class CompareResult {
	    base_text: string;
	    base_reasoning: string;
	    base_duration_ms: number;
	    base_tok_per_sec: number;
	    adapter_text: string;
	    adapter_reasoning: string;
	    adapter_duration_ms: number;
	    adapter_tok_per_sec: number;
	
	    static createFrom(source: any = {}) {
	        return new CompareResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.base_text = source["base_text"];
	        this.base_reasoning = source["base_reasoning"];
	        this.base_duration_ms = source["base_duration_ms"];
	        this.base_tok_per_sec = source["base_tok_per_sec"];
	        this.adapter_text = source["adapter_text"];
	        this.adapter_reasoning = source["adapter_reasoning"];
	        this.adapter_duration_ms = source["adapter_duration_ms"];
	        this.adapter_tok_per_sec = source["adapter_tok_per_sec"];
	    }
	}
	export class FuseRequest {
	    base_model_id: string;
	    adapter_id: string;
	    checkpoint: string;
	    output_dir: string;
	    output_name: string;
	    dequantize: boolean;
	
	    static createFrom(source: any = {}) {
	        return new FuseRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.base_model_id = source["base_model_id"];
	        this.adapter_id = source["adapter_id"];
	        this.checkpoint = source["checkpoint"];
	        this.output_dir = source["output_dir"];
	        this.output_name = source["output_name"];
	        this.dequantize = source["dequantize"];
	    }
	}
	export class PruneResult {
	    deleted: string[];
	    kept_count: number;
	    freed_bytes: number;
	
	    static createFrom(source: any = {}) {
	        return new PruneResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.deleted = source["deleted"];
	        this.kept_count = source["kept_count"];
	        this.freed_bytes = source["freed_bytes"];
	    }
	}

}

export namespace config {
	
	export class Paths {
	    app_support_dir: string;
	    db_path: string;
	    settings_path: string;
	    scripts_dir: string;
	    runtime_dir: string;
	    mlx_venv_dir: string;
	    gguf_venv_dir: string;
	    kb_venv_dir: string;
	    kb_models_dir: string;
	    torch_venv_dir: string;
	    gguf_tools_dir: string;
	    asr_venv_dir: string;
	    asr_models_dir: string;
	    tts_outputs_dir: string;
	    vlm_venv_dir: string;
	    mlx_audio_venv_dir: string;
	    qwen_audio_venv_dir: string;
	    chat_images_dir: string;
	    default_artifacts_dir: string;
	    default_hf_cache_dir: string;
	
	    static createFrom(source: any = {}) {
	        return new Paths(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.app_support_dir = source["app_support_dir"];
	        this.db_path = source["db_path"];
	        this.settings_path = source["settings_path"];
	        this.scripts_dir = source["scripts_dir"];
	        this.runtime_dir = source["runtime_dir"];
	        this.mlx_venv_dir = source["mlx_venv_dir"];
	        this.gguf_venv_dir = source["gguf_venv_dir"];
	        this.kb_venv_dir = source["kb_venv_dir"];
	        this.kb_models_dir = source["kb_models_dir"];
	        this.torch_venv_dir = source["torch_venv_dir"];
	        this.gguf_tools_dir = source["gguf_tools_dir"];
	        this.asr_venv_dir = source["asr_venv_dir"];
	        this.asr_models_dir = source["asr_models_dir"];
	        this.tts_outputs_dir = source["tts_outputs_dir"];
	        this.vlm_venv_dir = source["vlm_venv_dir"];
	        this.mlx_audio_venv_dir = source["mlx_audio_venv_dir"];
	        this.qwen_audio_venv_dir = source["qwen_audio_venv_dir"];
	        this.chat_images_dir = source["chat_images_dir"];
	        this.default_artifacts_dir = source["default_artifacts_dir"];
	        this.default_hf_cache_dir = source["default_hf_cache_dir"];
	    }
	}
	export class Settings {
	    hf_endpoint: string;
	    pypi_mirror: string;
	    python_install_mirror: string;
	    artifacts_root: string;
	    hf_cache_dirs: string[];
	    custom_llama_cpp_dir: string;
	    custom_uv_path: string;
	    default_port: number;
	    onboarding_done: boolean;
	    preferred_provider: string;
	    preferred_gpu_index: number;
	    experimental_qlora: boolean;
	    pytorch_index_url: string;
	
	    static createFrom(source: any = {}) {
	        return new Settings(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.hf_endpoint = source["hf_endpoint"];
	        this.pypi_mirror = source["pypi_mirror"];
	        this.python_install_mirror = source["python_install_mirror"];
	        this.artifacts_root = source["artifacts_root"];
	        this.hf_cache_dirs = source["hf_cache_dirs"];
	        this.custom_llama_cpp_dir = source["custom_llama_cpp_dir"];
	        this.custom_uv_path = source["custom_uv_path"];
	        this.default_port = source["default_port"];
	        this.onboarding_done = source["onboarding_done"];
	        this.preferred_provider = source["preferred_provider"];
	        this.preferred_gpu_index = source["preferred_gpu_index"];
	        this.experimental_qlora = source["experimental_qlora"];
	        this.pytorch_index_url = source["pytorch_index_url"];
	    }
	}

}

export namespace dataset {
	
	export class ChatTurn {
	    role: string;
	    content: string;
	
	    static createFrom(source: any = {}) {
	        return new ChatTurn(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.role = source["role"];
	        this.content = source["content"];
	    }
	}
	export class DatasetRecord {
	    id: string;
	    name: string;
	    parent_dataset_id: string;
	    dir_path: string;
	    format_type: string;
	    train_count: number;
	    valid_count: number;
	    test_count: number;
	    pending_count: number;
	    token_stats_json: string;
	    status: string;
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new DatasetRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.name = source["name"];
	        this.parent_dataset_id = source["parent_dataset_id"];
	        this.dir_path = source["dir_path"];
	        this.format_type = source["format_type"];
	        this.train_count = source["train_count"];
	        this.valid_count = source["valid_count"];
	        this.test_count = source["test_count"];
	        this.pending_count = source["pending_count"];
	        this.token_stats_json = source["token_stats_json"];
	        this.status = source["status"];
	        this.created_at = source["created_at"];
	    }
	}
	export class LineError {
	    line: number;
	    reason: string;
	    raw: string;
	
	    static createFrom(source: any = {}) {
	        return new LineError(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.line = source["line"];
	        this.reason = source["reason"];
	        this.raw = source["raw"];
	    }
	}
	export class OptimizeOptions {
	    strip_think: boolean;
	    deduplicate: boolean;
	    max_chars: number;
	    min_answer_char: number;
	    to_messages: boolean;
	
	    static createFrom(source: any = {}) {
	        return new OptimizeOptions(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.strip_think = source["strip_think"];
	        this.deduplicate = source["deduplicate"];
	        this.max_chars = source["max_chars"];
	        this.min_answer_char = source["min_answer_char"];
	        this.to_messages = source["to_messages"];
	    }
	}
	export class OptimizeReport {
	    format_type: string;
	    total_lines: number;
	    kept_lines: number;
	    dropped_invalid: number;
	    dropped_empty: number;
	    dropped_duplicate: number;
	    dropped_too_long: number;
	    think_stripped: number;
	    before_avg_chars: number;
	    after_avg_chars: number;
	    after_max_chars: number;
	    output_path: string;
	
	    static createFrom(source: any = {}) {
	        return new OptimizeReport(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.format_type = source["format_type"];
	        this.total_lines = source["total_lines"];
	        this.kept_lines = source["kept_lines"];
	        this.dropped_invalid = source["dropped_invalid"];
	        this.dropped_empty = source["dropped_empty"];
	        this.dropped_duplicate = source["dropped_duplicate"];
	        this.dropped_too_long = source["dropped_too_long"];
	        this.think_stripped = source["think_stripped"];
	        this.before_avg_chars = source["before_avg_chars"];
	        this.after_avg_chars = source["after_avg_chars"];
	        this.after_max_chars = source["after_max_chars"];
	        this.output_path = source["output_path"];
	    }
	}
	export class TemplatePreview {
	    index: number;
	    line: number;
	    format_type: string;
	    rendered: string;
	    token_count: number;
	    used_fallback: boolean;
	    warning?: string;
	
	    static createFrom(source: any = {}) {
	        return new TemplatePreview(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.index = source["index"];
	        this.line = source["line"];
	        this.format_type = source["format_type"];
	        this.rendered = source["rendered"];
	        this.token_count = source["token_count"];
	        this.used_fallback = source["used_fallback"];
	        this.warning = source["warning"];
	    }
	}
	export class TokenStats {
	    count: number;
	    min: number;
	    p50: number;
	    p95: number;
	    max: number;
	    mean: number;
	    max_seq: number;
	    over_limit_count: number;
	    over_limit_ratio: number;
	    used_fallback_template: boolean;
	
	    static createFrom(source: any = {}) {
	        return new TokenStats(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.count = source["count"];
	        this.min = source["min"];
	        this.p50 = source["p50"];
	        this.p95 = source["p95"];
	        this.max = source["max"];
	        this.mean = source["mean"];
	        this.max_seq = source["max_seq"];
	        this.over_limit_count = source["over_limit_count"];
	        this.over_limit_ratio = source["over_limit_ratio"];
	        this.used_fallback_template = source["used_fallback_template"];
	    }
	}
	export class ValidationReport {
	    format_type: string;
	    total_lines: number;
	    valid_lines: number;
	    blank_lines: number;
	    errors: LineError[];
	    sample_rows: string[];
	
	    static createFrom(source: any = {}) {
	        return new ValidationReport(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.format_type = source["format_type"];
	        this.total_lines = source["total_lines"];
	        this.valid_lines = source["valid_lines"];
	        this.blank_lines = source["blank_lines"];
	        this.errors = this.convertValues(source["errors"], LineError);
	        this.sample_rows = source["sample_rows"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}

}

export namespace env {
	
	export class BackendCapabilities {
	    backend: string;
	    provider: string;
	    supports_lora: boolean;
	    supports_dora: boolean;
	    supports_qlora: boolean;
	    qlora_experimental: boolean;
	    supports_bf16: boolean;
	    supports_fp16: boolean;
	    supports_convert_mlx: boolean;
	    supports_native_gguf: boolean;
	    max_recommended_params_b: number;
	    install_size_hint_gb: string;
	    required_free_disk_gb: number;
	    warnings: string[];
	
	    static createFrom(source: any = {}) {
	        return new BackendCapabilities(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.backend = source["backend"];
	        this.provider = source["provider"];
	        this.supports_lora = source["supports_lora"];
	        this.supports_dora = source["supports_dora"];
	        this.supports_qlora = source["supports_qlora"];
	        this.qlora_experimental = source["qlora_experimental"];
	        this.supports_bf16 = source["supports_bf16"];
	        this.supports_fp16 = source["supports_fp16"];
	        this.supports_convert_mlx = source["supports_convert_mlx"];
	        this.supports_native_gguf = source["supports_native_gguf"];
	        this.max_recommended_params_b = source["max_recommended_params_b"];
	        this.install_size_hint_gb = source["install_size_hint_gb"];
	        this.required_free_disk_gb = source["required_free_disk_gb"];
	        this.warnings = source["warnings"];
	    }
	}
	export class CacheCleanupResult {
	    cleaned_ids: string[];
	    freed_bytes: number;
	    removed_count: number;
	    warnings?: string[];
	
	    static createFrom(source: any = {}) {
	        return new CacheCleanupResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.cleaned_ids = source["cleaned_ids"];
	        this.freed_bytes = source["freed_bytes"];
	        this.removed_count = source["removed_count"];
	        this.warnings = source["warnings"];
	    }
	}
	export class CacheItem {
	    id: string;
	    label: string;
	    description: string;
	    size_bytes: number;
	    item_count: number;
	    safe: boolean;
	    paths?: string[];
	
	    static createFrom(source: any = {}) {
	        return new CacheItem(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.label = source["label"];
	        this.description = source["description"];
	        this.size_bytes = source["size_bytes"];
	        this.item_count = source["item_count"];
	        this.safe = source["safe"];
	        this.paths = source["paths"];
	    }
	}
	export class CacheScanReport {
	    items: CacheItem[];
	    total_bytes: number;
	
	    static createFrom(source: any = {}) {
	        return new CacheScanReport(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.items = this.convertValues(source["items"], CacheItem);
	        this.total_bytes = source["total_bytes"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	export class GPUInfo {
	    index: number;
	    name: string;
	    vendor: string;
	    vram_bytes: number;
	    vram_gb: number;
	    vram_uncertain: boolean;
	    is_discrete: boolean;
	    driver_version: string;
	    arch_tag: string;
	    cuda_version: string;
	    recommended_provider: string;
	    provider_note: string;
	
	    static createFrom(source: any = {}) {
	        return new GPUInfo(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.index = source["index"];
	        this.name = source["name"];
	        this.vendor = source["vendor"];
	        this.vram_bytes = source["vram_bytes"];
	        this.vram_gb = source["vram_gb"];
	        this.vram_uncertain = source["vram_uncertain"];
	        this.is_discrete = source["is_discrete"];
	        this.driver_version = source["driver_version"];
	        this.arch_tag = source["arch_tag"];
	        this.cuda_version = source["cuda_version"];
	        this.recommended_provider = source["recommended_provider"];
	        this.provider_note = source["provider_note"];
	    }
	}
	export class Status {
	    arch_supported: boolean;
	    arch: string;
	    chip_name: string;
	    total_mem_gb: number;
	    free_disk_gb: number;
	    memory_tier: string;
	    uv_path: string;
	    uv_source: string;
	    mlx_venv_ready: boolean;
	    mlx_lm_version: string;
	    mlx_version: string;
	    python_version: string;
	    llama_quantize_path: string;
	    convert_script_path: string;
	    gguf_venv_ready: boolean;
	    kb_venv_ready: boolean;
	    kb_model_ready: boolean;
	    kb_model_name: string;
	    kb_packages: string;
	    asr_venv_ready: boolean;
	    asr_packages: string;
	    vlm_venv_ready: boolean;
	    vlm_version: string;
	    torch_pillow_ready: boolean;
	    mlx_audio_venv_ready: boolean;
	    mlx_audio_version: string;
	    qwen_audio_venv_ready: boolean;
	    qwen_audio_packages: string;
	    qwen_audio_provider: string;
	    qwen_audio_provider_mismatch: boolean;
	    ollama_path: string;
	    platform: string;
	    backend: string;
	    provider: string;
	    installed_provider: string;
	    provider_mismatch: boolean;
	    os_version: string;
	    gpu_candidates: GPUInfo[];
	    selected_gpu?: GPUInfo;
	    vram_gb: number;
	    runtime_venv_ready: boolean;
	    torch_version: string;
	    llama_server_path: string;
	    capabilities: BackendCapabilities;
	
	    static createFrom(source: any = {}) {
	        return new Status(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.arch_supported = source["arch_supported"];
	        this.arch = source["arch"];
	        this.chip_name = source["chip_name"];
	        this.total_mem_gb = source["total_mem_gb"];
	        this.free_disk_gb = source["free_disk_gb"];
	        this.memory_tier = source["memory_tier"];
	        this.uv_path = source["uv_path"];
	        this.uv_source = source["uv_source"];
	        this.mlx_venv_ready = source["mlx_venv_ready"];
	        this.mlx_lm_version = source["mlx_lm_version"];
	        this.mlx_version = source["mlx_version"];
	        this.python_version = source["python_version"];
	        this.llama_quantize_path = source["llama_quantize_path"];
	        this.convert_script_path = source["convert_script_path"];
	        this.gguf_venv_ready = source["gguf_venv_ready"];
	        this.kb_venv_ready = source["kb_venv_ready"];
	        this.kb_model_ready = source["kb_model_ready"];
	        this.kb_model_name = source["kb_model_name"];
	        this.kb_packages = source["kb_packages"];
	        this.asr_venv_ready = source["asr_venv_ready"];
	        this.asr_packages = source["asr_packages"];
	        this.vlm_venv_ready = source["vlm_venv_ready"];
	        this.vlm_version = source["vlm_version"];
	        this.torch_pillow_ready = source["torch_pillow_ready"];
	        this.mlx_audio_venv_ready = source["mlx_audio_venv_ready"];
	        this.mlx_audio_version = source["mlx_audio_version"];
	        this.qwen_audio_venv_ready = source["qwen_audio_venv_ready"];
	        this.qwen_audio_packages = source["qwen_audio_packages"];
	        this.qwen_audio_provider = source["qwen_audio_provider"];
	        this.qwen_audio_provider_mismatch = source["qwen_audio_provider_mismatch"];
	        this.ollama_path = source["ollama_path"];
	        this.platform = source["platform"];
	        this.backend = source["backend"];
	        this.provider = source["provider"];
	        this.installed_provider = source["installed_provider"];
	        this.provider_mismatch = source["provider_mismatch"];
	        this.os_version = source["os_version"];
	        this.gpu_candidates = this.convertValues(source["gpu_candidates"], GPUInfo);
	        this.selected_gpu = this.convertValues(source["selected_gpu"], GPUInfo);
	        this.vram_gb = source["vram_gb"];
	        this.runtime_venv_ready = source["runtime_venv_ready"];
	        this.torch_version = source["torch_version"];
	        this.llama_server_path = source["llama_server_path"];
	        this.capabilities = this.convertValues(source["capabilities"], BackendCapabilities);
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}

}

export namespace kb {
	
	export class BackfillResult {
	    updated: number;
	    failed: number;
	    warning?: string;
	
	    static createFrom(source: any = {}) {
	        return new BackfillResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.updated = source["updated"];
	        this.failed = source["failed"];
	        this.warning = source["warning"];
	    }
	}
	export class Citation {
	    doc_id: string;
	    doc_name: string;
	    chunk_id: string;
	    chunk_index: number;
	    content: string;
	    score: number;
	    mode: string;
	
	    static createFrom(source: any = {}) {
	        return new Citation(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.doc_id = source["doc_id"];
	        this.doc_name = source["doc_name"];
	        this.chunk_id = source["chunk_id"];
	        this.chunk_index = source["chunk_index"];
	        this.content = source["content"];
	        this.score = source["score"];
	        this.mode = source["mode"];
	    }
	}
	export class KBDocument {
	    id: string;
	    kb_id: string;
	    file_name: string;
	    source_path: string;
	    file_type: string;
	    size_bytes: number;
	    chunk_count: number;
	    indexed_with_vec: boolean;
	    status: string;
	    error_summary: string;
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new KBDocument(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.kb_id = source["kb_id"];
	        this.file_name = source["file_name"];
	        this.source_path = source["source_path"];
	        this.file_type = source["file_type"];
	        this.size_bytes = source["size_bytes"];
	        this.chunk_count = source["chunk_count"];
	        this.indexed_with_vec = source["indexed_with_vec"];
	        this.status = source["status"];
	        this.error_summary = source["error_summary"];
	        this.created_at = source["created_at"];
	    }
	}
	export class ImportDocResult {
	    documents: KBDocument[];
	    warnings: string[];
	
	    static createFrom(source: any = {}) {
	        return new ImportDocResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.documents = this.convertValues(source["documents"], KBDocument);
	        this.warnings = source["warnings"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	export class KBBase {
	    id: string;
	    name: string;
	    description: string;
	    embed_model: string;
	    chunk_size: number;
	    chunk_overlap: number;
	    doc_count: number;
	    chunk_count: number;
	    vector_count: number;
	    created_at: number;
	    updated_at: number;
	
	    static createFrom(source: any = {}) {
	        return new KBBase(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.name = source["name"];
	        this.description = source["description"];
	        this.embed_model = source["embed_model"];
	        this.chunk_size = source["chunk_size"];
	        this.chunk_overlap = source["chunk_overlap"];
	        this.doc_count = source["doc_count"];
	        this.chunk_count = source["chunk_count"];
	        this.vector_count = source["vector_count"];
	        this.created_at = source["created_at"];
	        this.updated_at = source["updated_at"];
	    }
	}
	
	export class SearchResult {
	    mode: string;
	    citations: Citation[];
	    warning?: string;
	
	    static createFrom(source: any = {}) {
	        return new SearchResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.mode = source["mode"];
	        this.citations = this.convertValues(source["citations"], Citation);
	        this.warning = source["warning"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}

}

export namespace main {
	
	export class CleanCopyResult {
	    kept: number;
	    dropped: number;
	
	    static createFrom(source: any = {}) {
	        return new CleanCopyResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.kept = source["kept"];
	        this.dropped = source["dropped"];
	    }
	}
	export class ExportJobRecordDTO {
	    id: string;
	    kind: string;
	    source_model_id: string;
	    adapter_id: string;
	    checkpoint: string;
	    target_format: string;
	    output_path: string;
	    status: string;
	    error_summary: string;
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new ExportJobRecordDTO(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.kind = source["kind"];
	        this.source_model_id = source["source_model_id"];
	        this.adapter_id = source["adapter_id"];
	        this.checkpoint = source["checkpoint"];
	        this.target_format = source["target_format"];
	        this.output_path = source["output_path"];
	        this.status = source["status"];
	        this.error_summary = source["error_summary"];
	        this.created_at = source["created_at"];
	    }
	}
	export class ExportPlanDTO {
	    route: string;
	    needs_dequantize: boolean;
	    needs_llama_cpp: boolean;
	    needs_gguf_venv: boolean;
	    est_temp_bytes: number;
	    est_final_bytes: number;
	    peak_disk_bytes: number;
	    warnings: string[];
	
	    static createFrom(source: any = {}) {
	        return new ExportPlanDTO(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.route = source["route"];
	        this.needs_dequantize = source["needs_dequantize"];
	        this.needs_llama_cpp = source["needs_llama_cpp"];
	        this.needs_gguf_venv = source["needs_gguf_venv"];
	        this.est_temp_bytes = source["est_temp_bytes"];
	        this.est_final_bytes = source["est_final_bytes"];
	        this.peak_disk_bytes = source["peak_disk_bytes"];
	        this.warnings = source["warnings"];
	    }
	}
	export class ExportRequestDTO {
	    base_model_id: string;
	    adapter_id: string;
	    checkpoint: string;
	    target: string;
	    output_name: string;
	    output_dir: string;
	    cleanup_temp: boolean;
	
	    static createFrom(source: any = {}) {
	        return new ExportRequestDTO(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.base_model_id = source["base_model_id"];
	        this.adapter_id = source["adapter_id"];
	        this.checkpoint = source["checkpoint"];
	        this.target = source["target"];
	        this.output_name = source["output_name"];
	        this.output_dir = source["output_dir"];
	        this.cleanup_temp = source["cleanup_temp"];
	    }
	}
	export class TokenStatus {
	    configured: boolean;
	    source: string;
	
	    static createFrom(source: any = {}) {
	        return new TokenStatus(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.configured = source["configured"];
	        this.source = source["source"];
	    }
	}

}

export namespace media {
	
	export class ASRRequest {
	    audio_path: string;
	    model: string;
	    language: string;
	    device: string;
	    engine?: string;
	    model_id?: string;
	
	    static createFrom(source: any = {}) {
	        return new ASRRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.audio_path = source["audio_path"];
	        this.model = source["model"];
	        this.language = source["language"];
	        this.device = source["device"];
	        this.engine = source["engine"];
	        this.model_id = source["model_id"];
	    }
	}
	export class ASRSegment {
	    start: number;
	    end: number;
	    text: string;
	
	    static createFrom(source: any = {}) {
	        return new ASRSegment(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.start = source["start"];
	        this.end = source["end"];
	        this.text = source["text"];
	    }
	}
	export class ASRResult {
	    text: string;
	    language: string;
	    duration_sec: number;
	    device_used: string;
	    has_timestamps: boolean;
	    segments: ASRSegment[];
	    srt: string;
	
	    static createFrom(source: any = {}) {
	        return new ASRResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.text = source["text"];
	        this.language = source["language"];
	        this.duration_sec = source["duration_sec"];
	        this.device_used = source["device_used"];
	        this.has_timestamps = source["has_timestamps"];
	        this.segments = this.convertValues(source["segments"], ASRSegment);
	        this.srt = source["srt"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	
	export class ASRStreamRequest {
	    engine?: string;
	    model: string;
	    model_id?: string;
	    language: string;
	    device: string;
	
	    static createFrom(source: any = {}) {
	        return new ASRStreamRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.engine = source["engine"];
	        this.model = source["model"];
	        this.model_id = source["model_id"];
	        this.language = source["language"];
	        this.device = source["device"];
	    }
	}
	export class TTSRequest {
	    text: string;
	    voice: string;
	    lang: string;
	    speed: number;
	    engine?: string;
	    model_id?: string;
	    instruct?: string;
	    ref_audio_path?: string;
	    ref_text?: string;
	    device?: string;
	
	    static createFrom(source: any = {}) {
	        return new TTSRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.text = source["text"];
	        this.voice = source["voice"];
	        this.lang = source["lang"];
	        this.speed = source["speed"];
	        this.engine = source["engine"];
	        this.model_id = source["model_id"];
	        this.instruct = source["instruct"];
	        this.ref_audio_path = source["ref_audio_path"];
	        this.ref_text = source["ref_text"];
	        this.device = source["device"];
	    }
	}
	export class TTSResult {
	    output_path: string;
	    audio_data_url: string;
	    sample_rate: number;
	    duration_sec: number;
	    device_used?: string;
	    warning?: string;
	
	    static createFrom(source: any = {}) {
	        return new TTSResult(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.output_path = source["output_path"];
	        this.audio_data_url = source["audio_data_url"];
	        this.sample_rate = source["sample_rate"];
	        this.duration_sec = source["duration_sec"];
	        this.device_used = source["device_used"];
	        this.warning = source["warning"];
	    }
	}

}

export namespace model {
	
	export class ConvertRequest {
	    source_path: string;
	    output_dir: string;
	    quantize: boolean;
	    q_bits: number;
	    repo_id: string;
	
	    static createFrom(source: any = {}) {
	        return new ConvertRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.source_path = source["source_path"];
	        this.output_dir = source["output_dir"];
	        this.quantize = source["quantize"];
	        this.q_bits = source["q_bits"];
	        this.repo_id = source["repo_id"];
	    }
	}
	export class HFModelItem {
	    repo_id: string;
	    author: string;
	    downloads: number;
	    likes: number;
	    pipeline_tag: string;
	    tags: string[];
	    last_modified: string;
	    gated: boolean;
	    private: boolean;
	    params_total: number;
	    quant_bits: number;
	    est_size_bytes: number;
	
	    static createFrom(source: any = {}) {
	        return new HFModelItem(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.repo_id = source["repo_id"];
	        this.author = source["author"];
	        this.downloads = source["downloads"];
	        this.likes = source["likes"];
	        this.pipeline_tag = source["pipeline_tag"];
	        this.tags = source["tags"];
	        this.last_modified = source["last_modified"];
	        this.gated = source["gated"];
	        this.private = source["private"];
	        this.params_total = source["params_total"];
	        this.quant_bits = source["quant_bits"];
	        this.est_size_bytes = source["est_size_bytes"];
	    }
	}
	export class HFSearchOptions {
	    query: string;
	    category: string;
	    min_params: number;
	    max_params: number;
	    min_bytes: number;
	    max_bytes: number;
	    only_usable: boolean;
	    page: number;
	    page_size: number;
	
	    static createFrom(source: any = {}) {
	        return new HFSearchOptions(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.query = source["query"];
	        this.category = source["category"];
	        this.min_params = source["min_params"];
	        this.max_params = source["max_params"];
	        this.min_bytes = source["min_bytes"];
	        this.max_bytes = source["max_bytes"];
	        this.only_usable = source["only_usable"];
	        this.page = source["page"];
	        this.page_size = source["page_size"];
	    }
	}
	export class HFSearchPage {
	    items: HFModelItem[];
	    page: number;
	    page_size: number;
	    has_more: boolean;
	
	    static createFrom(source: any = {}) {
	        return new HFSearchPage(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.items = this.convertValues(source["items"], HFModelItem);
	        this.page = source["page"];
	        this.page_size = source["page_size"];
	        this.has_more = source["has_more"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	export class ModelRecord {
	    id: string;
	    repo_id: string;
	    local_path: string;
	    model_type: string;
	    quant_bits: number;
	    size_bytes: number;
	    source: string;
	    format: string;
	    native_gguf: boolean;
	    capability: string;
	    tts_model_type: string;
	    tts_speakers?: string[];
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new ModelRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.repo_id = source["repo_id"];
	        this.local_path = source["local_path"];
	        this.model_type = source["model_type"];
	        this.quant_bits = source["quant_bits"];
	        this.size_bytes = source["size_bytes"];
	        this.source = source["source"];
	        this.format = source["format"];
	        this.native_gguf = source["native_gguf"];
	        this.capability = source["capability"];
	        this.tts_model_type = source["tts_model_type"];
	        this.tts_speakers = source["tts_speakers"];
	        this.created_at = source["created_at"];
	    }
	}
	export class PresetModel {
	    repo_id: string;
	    title: string;
	    family: string;
	    params: string;
	    quant_bits: number;
	    min_mem_gb: number;
	    description: string;
	    tags: string[];
	    capability?: string;
	
	    static createFrom(source: any = {}) {
	        return new PresetModel(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.repo_id = source["repo_id"];
	        this.title = source["title"];
	        this.family = source["family"];
	        this.params = source["params"];
	        this.quant_bits = source["quant_bits"];
	        this.min_mem_gb = source["min_mem_gb"];
	        this.description = source["description"];
	        this.tags = source["tags"];
	        this.capability = source["capability"];
	    }
	}

}

export namespace server {
	
	export class ChatAttachment {
	    file_name: string;
	    mime_type: string;
	    size_bytes: number;
	
	    static createFrom(source: any = {}) {
	        return new ChatAttachment(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.file_name = source["file_name"];
	        this.mime_type = source["mime_type"];
	        this.size_bytes = source["size_bytes"];
	    }
	}
	export class Citation {
	    doc_id: string;
	    doc_name: string;
	    chunk_id: string;
	    chunk_index: number;
	    content: string;
	    score: number;
	    mode: string;
	
	    static createFrom(source: any = {}) {
	        return new Citation(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.doc_id = source["doc_id"];
	        this.doc_name = source["doc_name"];
	        this.chunk_id = source["chunk_id"];
	        this.chunk_index = source["chunk_index"];
	        this.content = source["content"];
	        this.score = source["score"];
	        this.mode = source["mode"];
	    }
	}
	export class ChatMessage {
	    id: string;
	    session_id: string;
	    role: string;
	    content: string;
	    reasoning: string;
	    ttft_ms: number;
	    tok_per_sec: number;
	    model_label: string;
	    citations?: Citation[];
	    attachments?: ChatAttachment[];
	    created_at: number;
	
	    static createFrom(source: any = {}) {
	        return new ChatMessage(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.session_id = source["session_id"];
	        this.role = source["role"];
	        this.content = source["content"];
	        this.reasoning = source["reasoning"];
	        this.ttft_ms = source["ttft_ms"];
	        this.tok_per_sec = source["tok_per_sec"];
	        this.model_label = source["model_label"];
	        this.citations = this.convertValues(source["citations"], Citation);
	        this.attachments = this.convertValues(source["attachments"], ChatAttachment);
	        this.created_at = source["created_at"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	export class ChatRequest {
	    session_id: string;
	    prompt: string;
	    system_prompt: string;
	    system_prompt_set?: boolean;
	    temperature?: number;
	    top_p: number;
	    max_tokens: number;
	    kb_id?: string;
	    kb_top_k?: number;
	    image_paths?: string[];
	
	    static createFrom(source: any = {}) {
	        return new ChatRequest(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.session_id = source["session_id"];
	        this.prompt = source["prompt"];
	        this.system_prompt = source["system_prompt"];
	        this.system_prompt_set = source["system_prompt_set"];
	        this.temperature = source["temperature"];
	        this.top_p = source["top_p"];
	        this.max_tokens = source["max_tokens"];
	        this.kb_id = source["kb_id"];
	        this.kb_top_k = source["kb_top_k"];
	        this.image_paths = source["image_paths"];
	    }
	}
	export class ChatSession {
	    id: string;
	    title: string;
	    system_prompt: string;
	    model_label: string;
	    created_at: number;
	    updated_at: number;
	
	    static createFrom(source: any = {}) {
	        return new ChatSession(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.title = source["title"];
	        this.system_prompt = source["system_prompt"];
	        this.model_label = source["model_label"];
	        this.created_at = source["created_at"];
	        this.updated_at = source["updated_at"];
	    }
	}
	
	export class CodeSnippets {
	    base_url: string;
	    model: string;
	    curl: string;
	    python: string;
	
	    static createFrom(source: any = {}) {
	        return new CodeSnippets(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.base_url = source["base_url"];
	        this.model = source["model"];
	        this.curl = source["curl"];
	        this.python = source["python"];
	    }
	}
	export class ServerConfig {
	    model_id: string;
	    gguf_path: string;
	    gpu_layers: number;
	    adapter_id: string;
	    checkpoint: string;
	    host: string;
	    port: number;
	    api_key: string;
	    default_temp: number;
	    default_top_p: number;
	    default_max_tokens: number;
	
	    static createFrom(source: any = {}) {
	        return new ServerConfig(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.model_id = source["model_id"];
	        this.gguf_path = source["gguf_path"];
	        this.gpu_layers = source["gpu_layers"];
	        this.adapter_id = source["adapter_id"];
	        this.checkpoint = source["checkpoint"];
	        this.host = source["host"];
	        this.port = source["port"];
	        this.api_key = source["api_key"];
	        this.default_temp = source["default_temp"];
	        this.default_top_p = source["default_top_p"];
	        this.default_max_tokens = source["default_max_tokens"];
	    }
	}
	export class Status {
	    running: boolean;
	    state: string;
	    host: string;
	    port: number;
	    model_label: string;
	    pid: number;
	    started_at: number;
	    has_api_key: boolean;
	    is_vlm: boolean;
	    error_message: string;
	
	    static createFrom(source: any = {}) {
	        return new Status(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.running = source["running"];
	        this.state = source["state"];
	        this.host = source["host"];
	        this.port = source["port"];
	        this.model_label = source["model_label"];
	        this.pid = source["pid"];
	        this.started_at = source["started_at"];
	        this.has_api_key = source["has_api_key"];
	        this.is_vlm = source["is_vlm"];
	        this.error_message = source["error_message"];
	    }
	}

}

export namespace sysmon {
	
	export class Snapshot {
	    arch: string;
	    total_mem_bytes: number;
	    used_mem_bytes: number;
	    free_disk_bytes: number;
	    total_disk_bytes: number;
	    chip_name: string;
	    os_version: string;
	
	    static createFrom(source: any = {}) {
	        return new Snapshot(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.arch = source["arch"];
	        this.total_mem_bytes = source["total_mem_bytes"];
	        this.used_mem_bytes = source["used_mem_bytes"];
	        this.free_disk_bytes = source["free_disk_bytes"];
	        this.total_disk_bytes = source["total_disk_bytes"];
	        this.chip_name = source["chip_name"];
	        this.os_version = source["os_version"];
	    }
	}

}

export namespace task {
	
	export class ActiveTask {
	    id: string;
	    kind: string;
	    title: string;
	    // Go type: time
	    started_at: any;
	    progress: number;
	    message: string;
	
	    static createFrom(source: any = {}) {
	        return new ActiveTask(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.kind = source["kind"];
	        this.title = source["title"];
	        this.started_at = this.convertValues(source["started_at"], null);
	        this.progress = source["progress"];
	        this.message = source["message"];
	    }
	
		convertValues(a: any, classs: any, asMap: boolean = false): any {
		    if (!a) {
		        return a;
		    }
		    if (a.slice && a.map) {
		        return (a as any[]).map(elem => this.convertValues(elem, classs));
		    } else if ("object" === typeof a) {
		        if (asMap) {
		            for (const key of Object.keys(a)) {
		                a[key] = new classs(a[key]);
		            }
		            return a;
		        }
		        return new classs(a);
		    }
		    return a;
		}
	}
	export class LogLine {
	    stream: string;
	    line: string;
	    timestamp: number;
	
	    static createFrom(source: any = {}) {
	        return new LogLine(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.stream = source["stream"];
	        this.line = source["line"];
	        this.timestamp = source["timestamp"];
	    }
	}

}

export namespace train {
	
	export class MemoryEstimate {
	    min_gb: number;
	    max_gb: number;
	    usage_ratio: number;
	    level: string;
	    advice: string;
	
	    static createFrom(source: any = {}) {
	        return new MemoryEstimate(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.min_gb = source["min_gb"];
	        this.max_gb = source["max_gb"];
	        this.usage_ratio = source["usage_ratio"];
	        this.level = source["level"];
	        this.advice = source["advice"];
	    }
	}
	export class MetricPoint {
	    step: number;
	    split: string;
	    loss: number;
	    lr: number;
	    it_per_sec: number;
	    tok_per_sec: number;
	    peak_mem_gb: number;
	    ts?: number;
	
	    static createFrom(source: any = {}) {
	        return new MetricPoint(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.step = source["step"];
	        this.split = source["split"];
	        this.loss = source["loss"];
	        this.lr = source["lr"];
	        this.it_per_sec = source["it_per_sec"];
	        this.tok_per_sec = source["tok_per_sec"];
	        this.peak_mem_gb = source["peak_mem_gb"];
	        this.ts = source["ts"];
	    }
	}
	export class RunConfig {
	    name: string;
	    base_model_id: string;
	    dataset_id: string;
	    mode: string;
	    iters: number;
	    batch_size: number;
	    learning_rate: number;
	    max_seq_length: number;
	    num_layers: number;
	    lora_rank: number;
	    lora_scale: number;
	    lora_dropout: number;
	    grad_checkpoint: boolean;
	    mask_prompt: boolean;
	    steps_per_report: number;
	    steps_per_eval: number;
	    save_every: number;
	    val_batches: number;
	    seed: number;
	    parent_run_id: string;
	    parent_checkpoint: string;
	    provider: string;
	    dtype: string;
	
	    static createFrom(source: any = {}) {
	        return new RunConfig(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.name = source["name"];
	        this.base_model_id = source["base_model_id"];
	        this.dataset_id = source["dataset_id"];
	        this.mode = source["mode"];
	        this.iters = source["iters"];
	        this.batch_size = source["batch_size"];
	        this.learning_rate = source["learning_rate"];
	        this.max_seq_length = source["max_seq_length"];
	        this.num_layers = source["num_layers"];
	        this.lora_rank = source["lora_rank"];
	        this.lora_scale = source["lora_scale"];
	        this.lora_dropout = source["lora_dropout"];
	        this.grad_checkpoint = source["grad_checkpoint"];
	        this.mask_prompt = source["mask_prompt"];
	        this.steps_per_report = source["steps_per_report"];
	        this.steps_per_eval = source["steps_per_eval"];
	        this.save_every = source["save_every"];
	        this.val_batches = source["val_batches"];
	        this.seed = source["seed"];
	        this.parent_run_id = source["parent_run_id"];
	        this.parent_checkpoint = source["parent_checkpoint"];
	        this.provider = source["provider"];
	        this.dtype = source["dtype"];
	    }
	}
	export class TrainingRunRecord {
	    id: string;
	    name: string;
	    parent_run_id: string;
	    parent_checkpoint: string;
	    base_model_id: string;
	    dataset_id: string;
	    adapter_dir: string;
	    config_yaml: string;
	    mode: string;
	    status: string;
	    best_val_loss?: number;
	    final_train_loss?: number;
	    started_at: number;
	    finished_at?: number;
	    error_summary?: string;
	
	    static createFrom(source: any = {}) {
	        return new TrainingRunRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.name = source["name"];
	        this.parent_run_id = source["parent_run_id"];
	        this.parent_checkpoint = source["parent_checkpoint"];
	        this.base_model_id = source["base_model_id"];
	        this.dataset_id = source["dataset_id"];
	        this.adapter_dir = source["adapter_dir"];
	        this.config_yaml = source["config_yaml"];
	        this.mode = source["mode"];
	        this.status = source["status"];
	        this.best_val_loss = source["best_val_loss"];
	        this.final_train_loss = source["final_train_loss"];
	        this.started_at = source["started_at"];
	        this.finished_at = source["finished_at"];
	        this.error_summary = source["error_summary"];
	    }
	}

}


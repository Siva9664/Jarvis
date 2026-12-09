package com.jarvis.models

data class HealthResponse(val status: String, val version: String)

data class Device(
    val device_id: String,
    val name: String,
    val os_name: String,
    val os_version: String,
    val arch: String,
    val ip_address: String,
    val status: String,
    val cpu_cores: Int,
    val ram_total_mb: Int,
    val has_gpu: Boolean,
    val gpu_name: String?,
    val disk_free_gb: Int,
    val capabilities: List<String>,
    val last_heartbeat: String,
    val ws_connected: Boolean
)

data class DeviceMetrics(
    val cpu_percent: Double,
    val ram_used_mb: Double,
    val gpu_util_percent: Double?,
    val disk_free_gb: Double,
    val active_workloads: Int
)

data class Task(
    val task_id: String,
    val session_id: String,
    val title: String,
    val description: String?,
    val assigned_device_id: String?,
    val status: String,
    val priority: Int,
    val project_path: String?,
    val command: String?,
    val result: Map<String, Any>?,
    val error: String?,
    val created_at: String,
    val updated_at: String,
    val completed_at: String?
)

data class Approval(
    val approval_id: String,
    val task_id: String,
    val device_id: String,
    val action_type: String,
    val description: String,
    val payload: Map<String, Any>,
    val diff: String?,
    val status: String,
    val created_at: String,
    val expires_at: String
)

data class Fact(
    val key: String,
    val value: String,
    val category: String,
    val updated_at: String
)

data class OllamaStatus(
    val online: Boolean,
    val url: String,
    val active_model: String,
    val available_models: List<String>,
    val error: String?
)

data class ChatResponse(val reply: String, val model: String)

data class SimpleResult(val success: Boolean)

data class SelectModelResult(val success: Boolean, val active_model: String)

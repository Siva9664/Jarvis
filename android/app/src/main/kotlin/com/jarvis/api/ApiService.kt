// src/main/kotlin/com/jarvis/api/ApiService.kt
package com.jarvis.api

import com.jarvis.models.*
import retrofit2.Call
import retrofit2.http.*

interface ApiService {
    // Health
    @GET("/health")
    fun health(): Call<HealthResponse>

    // Devices
    @GET("/api/devices")
    fun listDevices(): Call<List<Device>>

    @GET("/api/devices/{id}")
    fun getDevice(@Path("id") id: String): Call<Device>

    // Tasks
    @GET("/api/tasks")
    fun listTasks(): Call<List<Task>>

    @POST("/api/tasks")
    fun createTask(@Body payload: CreateTaskPayload): Call<Task>

    @POST("/api/tasks/{id}/cancel")
    fun cancelTask(@Path("id") id: String): Call<SimpleResult>

    // Approvals
    @GET("/api/approvals/pending")
    fun listPendingApprovals(): Call<List<Approval>>

    @POST("/api/approvals/{id}/resolve")
    fun resolveApproval(@Path("id") id: String, @Body payload: ResolveApprovalPayload): Call<SimpleResult>

    // Memory
    @GET("/api/memory/facts")
    fun listFacts(): Call<List<Fact>>

    @POST("/api/memory/facts")
    fun saveFact(@Body payload: SaveFactPayload): Call<SimpleResult>

    @GET("/api/memory/facts/search")
    fun searchFacts(@Query("q") query: String): Call<List<Fact>>

    // Chat
    @POST("/api/chat")
    fun chat(@Body payload: ChatPayload): Call<ChatResponse>

    // Models
    @GET("/api/models/status")
    fun getModelStatus(): Call<OllamaStatus>

    @POST("/api/models/select")
    fun selectModel(@Body payload: SelectModelPayload): Call<SelectModelResult>
}

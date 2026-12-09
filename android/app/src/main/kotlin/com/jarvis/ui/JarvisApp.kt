// src/main/kotlin/com/jarvis/ui/JarvisApp.kt
package com.jarvis.ui

import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.jarvis.ui.screens.*

@Composable
fun JarvisApp() {
    val navController = rememberNavController()
    Surface(
        modifier = Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.background
    ) {
        NavHost(navController = navController, startDestination = "overview") {
            composable("overview") { OverviewScreen(navController) }
            composable("devices") { DevicesScreen(navController) }
            composable("tasks") { TasksScreen(navController) }
            composable("chat") { ChatScreen(navController) }
            composable("approvals") { ApprovalsScreen(navController) }
            composable("memory") { MemoryScreen(navController) }
            composable("models") { ModelsScreen(navController) }
            composable("settings") { SettingsScreen(navController) }
        }
    }
}

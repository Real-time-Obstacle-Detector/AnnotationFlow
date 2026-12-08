/** Root component: query client and workspace providers around the shell. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";

import { ApiError } from "./api/client";
import { AppShell } from "./features/shell/AppShell";
import { WorkspaceProvider } from "./features/shell/workspace";

export function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 1000,
        refetchOnWindowFocus: false,
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 2,
      },
    },
  });
}

export function App() {
  const [client] = useState(makeQueryClient);
  return (
    <QueryClientProvider client={client}>
      <WorkspaceProvider>
        <AppShell />
      </WorkspaceProvider>
    </QueryClientProvider>
  );
}

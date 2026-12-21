// Per-repo auto-merge method (fork feature). Kept out of repos.ts so syncing
// with upstream Mira does not touch this API.

import { fetchJson, putJson } from "./http"

export type MergeMethod =
  | "inherit"
  | "repo"
  | "merge"
  | "squash"
  | "rebase"
  | "auto"

export interface MergePolicy {
  method: MergeMethod
  keep_commits_for: string[]
}

export const mergePolicyApi = {
  get: (owner: string, repo: string) =>
    fetchJson<MergePolicy>(`/api/repos/${owner}/${repo}/merge-policy`),
  save: (owner: string, repo: string, policy: MergePolicy) =>
    putJson<MergePolicy>(`/api/repos/${owner}/${repo}/merge-policy`, policy),
}

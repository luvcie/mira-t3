import { Loader2 } from "lucide-react"
import { useEffect, useState } from "react"

import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import {
  mergePolicyApi,
  type MergeMethod,
  type MergePolicy,
} from "@/lib/api/merge-policy"

const METHODS: { value: MergeMethod; label: string; hint: string }[] = [
  {
    value: "inherit",
    label: "Inherit",
    hint: "auto_merge.method from mira.yaml",
  },
  { value: "repo", label: "Repo default", hint: "the forge's own merge setting" },
  { value: "auto", label: "Auto", hint: "squash only after review fix rounds" },
  { value: "merge", label: "Merge commit", hint: "keep every commit" },
  { value: "squash", label: "Squash", hint: "one commit per PR" },
  { value: "rebase", label: "Rebase", hint: "replay commits on the base" },
]

// Rendered with key={owner/repo}, so navigating repos remounts it with fresh state.
export function MergePolicyCard({
  owner,
  repo,
}: {
  owner: string
  repo: string
}) {
  const [policy, setPolicy] = useState<MergePolicy | null>(null)
  const [loadError, setLoadError] = useState(false)
  const [loginsDraft, setLoginsDraft] = useState("")
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [error, setError] = useState("")

  useEffect(() => {
    let cancelled = false
    mergePolicyApi
      .get(owner, repo)
      .then((p) => {
        if (cancelled) return
        setPolicy(p)
        setLoginsDraft(p.keep_commits_for.join(", "))
      })
      .catch(() => {
        if (!cancelled) setLoadError(true)
      })
    return () => {
      cancelled = true
    }
  }, [owner, repo])

  const save = async () => {
    if (!policy) return
    setSaving(true)
    setError("")
    try {
      const logins = loginsDraft
        .split(",")
        .map((l) => l.trim())
        .filter(Boolean)
      const next = await mergePolicyApi.save(owner, repo, {
        method: policy.method,
        keep_commits_for: logins,
      })
      setPolicy(next)
      setLoginsDraft(next.keep_commits_for.join(", "))
      setSaved(true)
      setTimeout(() => setSaved(false), 2000)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save")
    } finally {
      setSaving(false)
    }
  }

  return (
    <Card className="mt-4">
      <CardHeader>
        <CardTitle>Merge Policy</CardTitle>
        <CardDescription>
          How Mira merges this repo's PRs when auto-merge is on.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {!policy ? (
          loadError ? (
            <p className="text-sm text-destructive">
              Could not load the merge policy for this repo. Reload the page to
              retry.
            </p>
          ) : (
            <p className="text-sm text-muted-foreground">Loading…</p>
          )
        ) : (
          <>
            <div className="space-y-2">
              {METHODS.map((m) => (
                <label
                  key={m.value}
                  className="flex items-center gap-2 text-sm"
                >
                  <input
                    type="radio"
                    name="merge-policy-method"
                    checked={policy.method === m.value}
                    onChange={() => setPolicy({ ...policy, method: m.value })}
                    className="size-4 accent-primary"
                  />
                  <span className="font-medium">{m.label}</span>
                  <span className="text-xs text-muted-foreground">
                    {m.hint}
                  </span>
                </label>
              ))}
            </div>
            <div className="space-y-2">
              <label
                htmlFor="merge-policy-logins"
                className="text-sm font-medium"
              >
                Never squash commits by
              </label>
              <Input
                id="merge-policy-logins"
                className="max-w-md font-mono text-sm"
                placeholder="e.g. dbvrnylh, mira-aure"
                value={loginsDraft}
                onChange={(e) => setLoginsDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") save()
                }}
              />
              <p className="text-xs text-muted-foreground">
                Comma-separated GitHub usernames. A PR containing any commit by
                them gets a merge commit instead of a squash, so each of their
                commits stays in history.
              </p>
            </div>
            <div className="flex items-center gap-3 pt-2">
              <Button size="sm" onClick={save} disabled={saving}>
                {saving && <Loader2 className="mr-2 h-3 w-3 animate-spin" />}
                Save merge policy
              </Button>
              {saved && (
                <span className="text-xs text-muted-foreground">Saved</span>
              )}
              {error && <p className="text-xs text-destructive">{error}</p>}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  )
}

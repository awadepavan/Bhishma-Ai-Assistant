import { redirect } from "next/navigation"

/** The product is the conversation, so the root goes straight to a new one. */
export default function Home() {
  redirect("/chat")
}
